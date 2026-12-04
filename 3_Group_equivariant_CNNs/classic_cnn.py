from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
from tempfile import mkdtemp
import matplotlib.pyplot as plt


class ClassicCNN(torch.nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        channels = (16, 29, 62, 127, 262)
        layers = [torch.nn.Conv2d(1, channels[0], 3, padding=1)]
        for idx, (cin, cout) in enumerate(zip(channels, channels[1:])):
            last = idx == len(channels) - 2
            layers.extend([
                torch.nn.Conv2d(cin, cout, 3, padding=1),
                torch.nn.MaxPool2d(3, stride=1 if last else 2, padding=0 if last else 1),
                torch.nn.ReLU(),
            ])
        self.features = torch.nn.Sequential(*layers)
        self.classifier = torch.nn.Linear(channels[-1], n_classes)

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=(-2, -1)))


def wczytaj_dane(folder, batch_size=4):
    """Wczytuje train.npz, val.npz i test.npz dla jednego zakresu n."""
    folder = Path(folder)
    loadery = {}

    for split in ("train", "val", "test"):
        with np.load(folder / f"{split}.npz") as dane:
            obrazy = torch.from_numpy(dane["images"]).float()
            n = torch.from_numpy(dane["n"]).long()

        # Wszystkie trzy zbiory korzystają z tego samego numerowania klas.
        if split == "train":
            n_min = n.min().item()

        etykiety = n - n_min
        dataset = TensorDataset(obrazy, etykiety)

        loadery[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
        )

    return loadery["train"], loadery["val"], loadery["test"]

def trenuj_epoke(model, loader, optimizer, criterion, device):
    """Trenuje przez jedną epokę i zwraca średni loss oraz accuracy."""
    model.train()
    suma_loss = 0.0
    poprawne = 0
    liczba_probek = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        suma_loss += loss.item() * batch_size
        poprawne += (logits.argmax(dim=1) == y).sum().item()
        liczba_probek += batch_size

    return suma_loss / liczba_probek, poprawne / liczba_probek

@torch.inference_mode()
def ocen_model(model, loader, criterion, device):
    """Oblicza metryki i zwraca etykiety oraz predykcje w kolejności próbek."""
    model.eval()
    suma_loss = 0.0
    etykiety = []
    predykcje = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        suma_loss += loss.item() * y.size(0)
        etykiety.append(y.cpu())
        predykcje.append(logits.argmax(dim=1).cpu())

    y_true = torch.cat(etykiety)
    y_pred = torch.cat(predykcje)

    return {
        "loss": suma_loss / len(y_true),
        "accuracy": (y_true == y_pred).float().mean().item(),
        "y_true": y_true,
        "y_pred": y_pred,
    }

def aktualizuj_wykres_lossu(historia, fig, ax, plik):
    """Odświeża wykres po epoce i zapisuje jego aktualną wersję."""
    epoki = np.arange(1, len(historia["train_loss"]) + 1)

    ax.clear()
    ax.plot(epoki, historia["train_loss"], "o-", label="Trening")
    ax.plot(epoki, historia["val_loss"], "s-", label="Walidacja")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Przebieg uczenia ClassicCNN")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.savefig(plik, dpi=150)
    fig.canvas.draw_idle()
    fig.canvas.flush_events()

def zapisz_macierz_pomylek(y_true, y_pred, klasy_n, plik):
    """Rysuje macierz pomyłek. Wiersz = prawdziwe n, kolumna = przewidziane n."""
    y_true = torch.as_tensor(y_true).detach().cpu().numpy()
    y_pred = torch.as_tensor(y_pred).detach().cpu().numpy()
    liczba_klas = len(klasy_n)

    macierz = np.zeros((liczba_klas, liczba_klas), dtype=int)
    np.add.at(macierz, (y_true, y_pred), 1)

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    obraz = ax.imshow(macierz, cmap="Blues", vmin=0)
    fig.colorbar(obraz, ax=ax, label="Liczba obrazów")

    indeksy = np.arange(liczba_klas)
    ax.set_xticks(indeksy, labels=klasy_n)
    ax.set_yticks(indeksy, labels=klasy_n)
    ax.set_xlabel("Przewidziane n")
    ax.set_ylabel("Prawdziwe n")
    ax.set_title("Macierz pomyłek — zbiór testowy")

    for i, j in np.ndindex(macierz.shape):
        liczba = macierz[i, j]
        kolor = "white" if liczba > macierz.max() / 2 else "black"
        ax.text(j, i, str(liczba), ha="center", va="center", color=kolor)

    fig.savefig(plik, dpi=180)
    plt.close(fig)
    return macierz

def trenuj_model(model, train_loader, val_loader, device, epochs=20, lr=1e-3, folder_wynikow=Path("wyniki")):
    """Trenuje model i przywraca wagi z epoki o najmniejszym val_loss."""
    if epochs < 1:
        raise ValueError("Liczba epok musi wynosić co najmniej 1.")

    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    historia = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    najlepszy_loss = float("inf")
    najlepsze_wagi = None

    # SAVING RESULTS
    folder_wynikow = Path(folder_wynikow)
    folder_wynikow.mkdir(parents=True, exist_ok=True)

    fig_loss, ax_loss = plt.subplots(figsize=(7, 4), constrained_layout=True)
    plt.show(block=False)

    for epoka in range(1, epochs + 1):
        train_loss, train_acc = trenuj_epoke(
            model, train_loader, optimizer, criterion, device
        )
        val = ocen_model(model, val_loader, criterion, device)

        historia["train_loss"].append(train_loss)
        historia["train_accuracy"].append(train_acc)
        historia["val_loss"].append(val["loss"])
        historia["val_accuracy"].append(val["accuracy"])

        aktualizuj_wykres_lossu(historia, fig_loss, ax_loss, folder_wynikow / "loss.png")

        if val["loss"] < najlepszy_loss:
            najlepszy_loss = val["loss"]
            najlepsza_epoka = epoka
            najlepsze_wagi = deepcopy(model.state_dict())
            torch.save(najlepsze_wagi, folder_wynikow / "ClassicCNN_best.pt")

        print(
            f"Epoka {epoka:2d}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.1%} | "
            f"val loss {val['loss']:.4f}, acc {val['accuracy']:.1%}",
            flush=True,
        )

    if najlepsze_wagi is None:
        raise RuntimeError("Trening nie uzyskał skończonej straty walidacyjnej.")

    model.load_state_dict(najlepsze_wagi)
    print(f"Wybrana epoka: {najlepsza_epoka}, val_loss = {najlepszy_loss:.4f}")
    plt.close(fig_loss)
    return historia

BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-3
SEED = 42


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Urządzenie:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    folder = Path(__file__).resolve().parent / "orbital_datasets" / "n_1_5"
    train_loader, val_loader, test_loader = wczytaj_dane(folder, batch_size=BATCH_SIZE)

    # Confusion matrix
    klasy_n = [1, 2, 3, 4, 5]
    folder_wynikow = Path(__file__).resolve().parent / "wyniki_classic_cnn" / folder.name
    folder_wynikow.mkdir(parents=True, exist_ok=True)
    folder_wynikow = Path(mkdtemp(prefix="trening_", dir=folder_wynikow))
    print("Wyniki:", folder_wynikow)

    model = ClassicCNN(n_classes=len(klasy_n))
    liczba_parametrow = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Liczba uczonych parametrów: {liczba_parametrow}")
    historia = trenuj_model(
        model, train_loader, val_loader, device,
        epochs=EPOCHS, lr=LR, folder_wynikow=folder_wynikow,
    )

    test = ocen_model(model, test_loader, torch.nn.CrossEntropyLoss(), device)
    print(f"Test | loss {test['loss']:.4f}, accuracy {test['accuracy']:.1%}")

    macierz = zapisz_macierz_pomylek(
        test["y_true"], test["y_pred"], klasy_n,
        folder_wynikow / "confusion_matrix_test.png",
        )


if __name__ == "__main__":
    main()
