from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
import matplotlib.pyplot as plt


# A 90-deg rotation operation, where r is the number of rotations applied (i.e., r = 0, 1, 2, 3) indexing the $C_4$ group elements.
def rotate(x, r):
    return x.rot90(r, dims=(-2, -1))

class LiftingConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):

        super(LiftingConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = padding
        self.out_channels = out_channels
        self.in_channels = in_channels

        # let's create a tensor which stores the learnable filters
        # this layer have `out_channels x in_channels` different learnable filters, each of shape `kernel_size x kernel_size`
        randn_t = torch.randn(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        self.weight = torch.nn.Parameter(randn_t/np.sqrt(self.out_channels * self.in_channels), requires_grad=True)

        # bias is shared over the 4 rotations
        # it has `out_channels` learnable parameters, one for each independent output
        self.bias = torch.nn.Parameter(torch.zeros(self.out_channels), requires_grad=True)

    def build_filter(self):

        # now we build the bigger filter of shape `out_channels x 4 x in_channels x kernel_size x kernel_size` by rotating 4 times
        # it should contain the learnable filter rotated `r` times
        _filter = torch.stack([rotate(self.weight, r) for r in range(4)], dim=1)  # stack concateantes along a new dimension dim

        # now build the `_bias[:, i]` should contain a copy of the learnable bias for each `i=0,1,2,3`
        _bias = torch.stack([self.bias for r in range(4)], dim=1)
        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (self.out_channels, 4, self.in_channels, self.kernel_size, self.kernel_size)

        # to be able to use torch.conv2d, we need to reshape the filter and bias to stack together all filters
        _filter = _filter.reshape(self.out_channels * 4, self.in_channels, self.kernel_size, self.kernel_size)
        _bias = _bias.reshape(self.out_channels * 4)

        out = torch.conv2d(x, _filter,
                        stride=self.stride,
                        padding=self.padding,
                        dilation=self.dilation,
                        bias=_bias)
        # `out` has now shape `batch_size x out_channels*4 x W x H`
        # we need to reshape it to `batch_size x out_channels x 4 x W x H` to have the shape we expect
        return out.view(-1, self.out_channels, 4, out.shape[-2], out.shape[-1])

class GroupConv2d(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0):

        super(GroupConv2d, self).__init__()

        self.kernel_size = kernel_size
        self.stride = 1
        self.dilation = 1
        self.padding = padding
        self.out_channels = out_channels
        self.in_channels = in_channels

        # this layer should have `out_channels x in_channels` different learnable filters, each of shape `4 x kernel_size x kernel_size`
        randn_t = torch.randn(self.out_channels, self.in_channels, 4, self.kernel_size, self.kernel_size)
        self.weight = torch.nn.Parameter(randn_t/np.sqrt(self.out_channels * self.in_channels), requires_grad=True)

        # bias is shared over the 4 rotations
        # it has `out_channels` learnable parameters, one for each independent output
        self.bias = torch.nn.Parameter(torch.zeros(self.out_channels), requires_grad=True)

    def build_filter(self):

        # now we build the bigger filter of shape `out_channels x 4 x in_channels x 4 x kernel_size x kernel_size` by rotating 4 times
        # it should contain the learnable filter rotated `r` times
        _filter = torch.stack([rotate(self.weight, r).roll(r, dims=-3) for r in range(4)], dim=1)  # stack concateantes along a new dimension dim

        # now build the `_bias[:, i]` should contain a copy of the learnable bias for each `i=0,1,2,3`
        _bias = torch.stack([self.bias for r in range(4)], dim=1)

        return _filter, _bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        _filter, _bias = self.build_filter()

        assert _bias.shape == (self.out_channels, 4)
        assert _filter.shape == (self.out_channels, 4, self.in_channels, 4, self.kernel_size, self.kernel_size)

        # to be able to use torch.conv2d, we need to reshape the filter and bias to stack together all filters
        _filter = _filter.reshape(self.out_channels * 4, self.in_channels * 4, self.kernel_size, self.kernel_size)
        _bias = _bias.reshape(self.out_channels * 4)

        # this time, also the input has shape `batch_size x in_channels x 4 x W x H`
        # so we need to reshape it to `batch_size x in_channels*4 x W x H` to be able to use torch.conv2d
        x = x.view(x.shape[0], self.in_channels*4, x.shape[-2], x.shape[-1])

        out = torch.conv2d(x, _filter,
                        stride=self.stride,
                        padding=self.padding,
                        dilation=self.dilation,
                        bias=_bias)

        # `out` has now shape `batch_size x out_channels*4 x W x H`
        # we need to reshape it to `batch_size x out_channels x 4 x W x H` to have the shape we expect
        return out.view(-1, self.out_channels, 4, out.shape[-2], out.shape[-1])

class C4CNN(torch.nn.Module):
    def __init__(self, n_classes=10):

        super(C4CNN, self).__init__()
        in_channels = 1
        channels = [8, 16, 32, 64, 128]
        kernel_size = 3

        self.lifting = LiftingConv2d(in_channels=in_channels, out_channels=channels[0], kernel_size = kernel_size, padding=1)
        self.hidden_layers = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    GroupConv2d(in_channels=channels[nc], out_channels=channels[nc+1], kernel_size = kernel_size, padding=1),
                    torch.nn.MaxPool3d(kernel_size=(1,3,3), stride=(1,2,2), padding=(0,1,1)),
                    torch.nn.ReLU()
                ) for nc in range(len(channels[:-1]) - 1)
            ]
        )
        self.output_layer = torch.nn.Sequential(
                    GroupConv2d(in_channels=channels[-2], out_channels=channels[-1], kernel_size = kernel_size, padding=1),
                    torch.nn.MaxPool3d(kernel_size=(4,3,3), stride=(1,1,1), padding=(0,0,0)),
                    torch.nn.ReLU())
        self.classifier = torch.nn.Linear(channels[-1], n_classes)

    def forward(self, x):
        x = self.lifting(x)
        for layer in self.hidden_layers:
            x = layer(x)

        x = self.output_layer(x)       # [B, 128, 1, H, W]
        x = x.mean(dim=(2, 3, 4))      # [B, 128]
        return self.classifier(x)      # [B, n_classes]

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
    ax.set_title("Przebieg uczenia C4CNN")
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
            torch.save(najlepsze_wagi, folder_wynikow / "C4CNN_best.pt")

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
    return historia                 # cztery etykiety z zakresu 0–4

BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-3
SEED = 42

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Urządzenie:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

folder = Path(__file__).resolve().parent / "orbital_datasets" / "n_1_5"
train_loader, val_loader, test_loader = wczytaj_dane(folder, batch_size=BATCH_SIZE)

# Confusion matrix
klasy_n = [1, 2, 3, 4, 5]
folder_wynikow = Path(__file__).resolve().parent / "wyniki" / folder.name

model = C4CNN(n_classes=len(klasy_n))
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
