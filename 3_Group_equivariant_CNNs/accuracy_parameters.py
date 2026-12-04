"""Porównanie CNN i C4CNN na orbital_datasets/n_1_5."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from classic_cnn import BATCH_SIZE, EPOCHS, LR, SEED, ocen_model, trenuj_epoke, wczytaj_dane


ROOT = Path(__file__).resolve().parent
# Liczba parametrów -> (kanały C4CNN, kanały CNN), dla pięciu klas.
BUDGETS = {
    24725: ((2, 4, 8, 16, 32), (4, 7, 13, 33, 65)),
    98405: ((4, 8, 16, 32, 64), (8, 14, 34, 64, 126)),
    221045: ((6, 12, 24, 48, 96), (12, 25, 45, 89, 213)),
    392645: ((8, 16, 32, 64, 128), (16, 29, 62, 127, 262)),
}


class C4Conv(nn.Module):
    """Splot z h2o ze spłaszczonymi osiami kanałów i orientacji na wyjściu."""

    def __init__(self, cin, cout, lifting=False):
        super().__init__()
        self.lifting = lifting
        shape = (cout, cin, 3, 3) if lifting else (cout, cin, 4, 3, 3)
        self.weight = nn.Parameter(torch.randn(shape) / (cin * cout) ** 0.5)
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        filters = []
        for r in range(4):
            weight = self.weight.rot90(r, (-2, -1))
            if not self.lifting:
                weight = weight.roll(r, dims=2).flatten(1, 2)
            filters.append(weight)
        weight = torch.stack(filters, dim=1).flatten(0, 1)
        return nn.functional.conv2d(x, weight, self.bias.repeat_interleave(4), padding=1)


class OrbitalCNN(nn.Module):
    def __init__(self, channels, group):
        super().__init__()
        self.group = group
        first = C4Conv(1, channels[0], lifting=True) if group else nn.Conv2d(1, channels[0], 3, padding=1)
        layers = [first]
        for idx, (cin, cout) in enumerate(zip(channels, channels[1:])):
            last = idx == len(channels) - 2
            conv = C4Conv(cin, cout) if group else nn.Conv2d(cin, cout, 3, padding=1)
            layers.extend([conv, nn.MaxPool2d(3, stride=1 if last else 2, padding=0 if last else 1)])
            if group and last:
                layers.extend([nn.Unflatten(1, (cout, 4)), nn.MaxPool3d((4, 1, 1)), nn.Flatten(1, 2)])
            layers.append(nn.ReLU())
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels[-1], 5)

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=(-2, -1)))


def train_and_score(model, loaders, device, epochs):
    train, val, test = loaders
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_loss = float("inf")
    best_weights = None
    for epoch in range(1, epochs + 1):
        trenuj_epoke(model, train, optimizer, criterion, device)
        validation = ocen_model(model, val, criterion, device)
        print(f"  Epoka {epoch}/{epochs}, val loss {validation['loss']:.4f}", flush=True)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
    if best_weights is None:
        raise RuntimeError("Brak wag o skończonym val loss.")
    model.load_state_dict(best_weights)
    accuracy = ocen_model(model, test, criterion, device)["accuracy"]
    return best_epoch, accuracy


def plot_results(rows, path):
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    scores = [100 * float(r["test_accuracy"]) for r in rows]
    margin = max(0.5, (max(scores) - min(scores)) * 0.12)
    for name, marker in [("CNN", "o"), ("C4CNN", "s")]:
        points = sorted((int(r["parameters"]), 100 * float(r["test_accuracy"])) for r in rows if r["model"] == name)
        if points:
            x, y = zip(*points)
            ax.plot(x, y, marker=marker, label=name)
    budgets = sorted({int(r["parameters"]) for r in rows})
    ax.set_xticks(budgets, labels=[f"{n:,}".replace(",", " ") for n in budgets])
    ax.set(xlabel="Liczba uczonych parametrów", ylabel="Trafność na zbiorze testowym [%]",
           ylim=(max(-0.15, min(scores) - margin), min(100.5, max(scores) + margin)))
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS, default=list(BUDGETS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("--epochs i --batch-size muszą być dodatnie")

    loaders = wczytaj_dane(ROOT / "orbital_datasets" / "n_1_5", args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = ROOT / "wyniki_accuracy_parameters"
    parent.mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix="porownanie_", dir=parent))
    print(f"Urządzenie: {device}. Wyniki: {out}", flush=True)
    rows = []
    with (out / "wyniki.csv").open("x", newline="", encoding="utf-8") as file:
        fields = ["model", "parameters", "seed", "epochs", "batch_size", "best_epoch", "test_accuracy"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for budget in sorted(set(args.budgets)):
            for name, widths in zip(("C4CNN", "CNN"), BUDGETS[budget]):
                torch.manual_seed(args.seed)
                model = OrbitalCNN(widths, group=name == "C4CNN")
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if count != budget:
                    raise ValueError(f"{name}: {count} parametrów zamiast {budget}")
                # Reset po inicjalizacji wag daje obu modelom tę samą kolejność minibatchy.
                torch.manual_seed(args.seed)
                print(f"{name}, {count} parametrów", flush=True)
                epoch, accuracy = train_and_score(model, loaders, device, args.epochs)
                print(f"  Test accuracy: {accuracy:.2%}", flush=True)
                row = dict(model=name, parameters=count, seed=args.seed, epochs=args.epochs,
                           batch_size=args.batch_size, best_epoch=epoch, test_accuracy=accuracy)
                writer.writerow(row)
                file.flush()
                rows.append(row)
                plot_results(rows, out / "accuracy_parameters.png")


if __name__ == "__main__":
    main()
