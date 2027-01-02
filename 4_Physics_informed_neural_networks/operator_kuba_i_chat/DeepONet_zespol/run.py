"""Eksperymenty DeepONet dla -u'' = f. Uruchom python run.py --profile full."""
import argparse
import copy
import platform
from dataclasses import replace
import numpy as np
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn


# Parametry do edycji przy uruchamianiu w VS Code.
@dataclass
class Config:
    m: int = 50             # liczba sensorów, razem z końcami
    q: int = 100            # punkty wyjściowe lub punkty kolokacji na funkcję
    k: int = 5
    n_train: int = 1000
    n_val: int = 100
    n_test: int = 100
    width: int = 64
    depth: int = 3
    latent: int = 32        # P, wymiar wektorów branch i trunk
    batch: int = 50
    epochs: int = 200
    steps: int = 20         # aktualizacje w jednym bloku walidacji
    lr: float = 1e-3
    boundary_lambda: float = 10.0
    hard_bc: bool = False   # True wymusza oba warunki dokładnie
    seed: int = 42          # inicjalizacja, tasowanie i kolokacja
    data_seed: int = 123    # te same dane przy zmianie seed
    method: str = "supervised"
    checkpoint: int = 10    # co ile bloków zapisać stan do wznowienia
    threads: int = 2        # tylko dla CPU


def evaluate_source(a, x):
    """a: [B,K]. x: wspólna siatka [Q] lub indywidualne punkty [B,Q,1]."""
    k = torch.arange(1, a.shape[-1] + 1, device=a.device, dtype=a.dtype)
    if x.ndim == 1:
        return a @ torch.sin(math.pi * x[:, None] * k).T
    return (a[:, None, :] * torch.sin(math.pi * x * k)).sum(-1)


def exact_solution(a, x):
    k = torch.arange(1, a.shape[-1] + 1, device=a.device, dtype=a.dtype)
    return evaluate_source(a / (math.pi * k)**2, x)


class MLP(nn.Sequential):
    def __init__(self, input_dim, output_dim, width, depth):
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(input_dim, width), nn.Tanh()])
            input_dim = width
        super().__init__(*layers, nn.Linear(input_dim, output_dim))


class DeepONet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.branch = MLP(cfg.m, cfg.latent, cfg.width, cfg.depth)
        self.trunk = MLP(1, cfg.latent, cfg.width, cfg.depth)
        self.bias = nn.Parameter(torch.zeros(1))
        self.hard_bc = cfg.hard_bc

    def forward(self, f_sensors, x):
        b = self.branch(f_sensors)
        if x.ndim == 1:  # wspólną siatkę wystarczy przepuścić przez trunk raz
            u = b @ self.trunk(x[:, None]).T + self.bias
            z = x
        else:  # do autograd każdy przykład dostaje własne współrzędne
            u = torch.einsum("bp,bqp->bq", b, self.trunk(x)) + self.bias
            z = x.squeeze(-1)
        return z * (1 - z) * u if self.hard_bc else u


def physics_loss(model, f_sensors, a, x, weight, training=True):
    """Wykorzystuje wyłącznie źródło, równanie i warunki brzegowe."""
    source = evaluate_source(a, x)
    x = x.detach().requires_grad_(True)
    u = model(f_sensors, x)
    ux = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    uxx = torch.autograd.grad(ux.sum(), x, create_graph=training)[0]
    residual = (-uxx.squeeze(-1) - source).square().mean()
    if model.hard_bc:
        return residual
    ends = model(f_sensors, x.new_tensor([0., 1.]))
    return residual + weight * ends.square().sum(dim=1).mean()


def relative_l2(pred, truth):
    """Błąd osobno dla każdej funkcji. Wynik 0.01 oznacza 1%."""
    return (pred - truth).norm(dim=1) / truth.norm(dim=1).clamp_min(1e-12)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def plan(profile):
    if profile == "smoke":
        return (Config(m=24, q=32, n_train=40, n_val=12, n_test=16, batch=8,
                       epochs=3, steps=5, width=16, depth=2, latent=8, checkpoint=1),
                [42, 43], [2, 5, 8], [8, 16], [1, 2], [16, 40, 64])
    return (Config(), [42, 43, 44], [2, 4, 5, 8, 16, 32, 64, 128],
            [16, 32, 64, 128, 256], [1, 2, 3, 4, 5], [50, 100, 250, 500, 1000, 2500, 5000])


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                       encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(c):
    return (f"{c.method}_K{c.k}_P{c.latent}_W{c.width}_D{c.depth}_N{c.n_train}"
            f"_BC{int(c.hard_bc)}_s{c.seed}")


def dataset(c, maximum, device):
    # Wspólny bank. Każdy mniejszy zbiór jest prefiksem większego.
    def bank(n, offset):
        g = torch.Generator().manual_seed(c.data_seed + offset)
        return torch.randn(n, 10, generator=g)[:, :c.k].contiguous().to(device)
    return (bank(maximum, 0)[:c.n_train], bank(c.n_val, 1),
            torch.linspace(0, 1, c.m, device=device),
            torch.linspace(0, 1, c.q, device=device))


def minibatches(n, size, steps, rng, device):
    # Przechodzimy po kolejnych permutacjach. Zbiór większy od bloku
    # jest kontynuowany po walidacji, bez pomijania końcowych przykładów.
    buf = torch.empty(0, dtype=torch.long, device=device)
    while True:
        while buf.numel() < size * steps:
            buf = torch.cat((buf, torch.randperm(n, generator=rng, device=device)))
        block, buf = buf[:size * steps], buf[size * steps:]
        yield block.view(steps, size)


def train(c, folder, maximum, device):
    torch.manual_seed(c.seed)
    model = DeepONet(c).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    a, av, sensors, q = dataset(c, maximum, device)
    sup = c.method == "supervised"
    f, fv = evaluate_source(a, sensors), evaluate_source(av, sensors)
    target = exact_solution(a, q) if sup else None
    shuffle = torch.Generator(device=device).manual_seed(c.seed + 1)
    coll = torch.Generator(device=device).manual_seed(c.seed + 2)
    fixed = torch.Generator(device=device).manual_seed(c.data_seed + 3)
    xv = torch.rand(c.n_val, c.q, 1, generator=fixed, device=device)
    best, weights, history, seconds = math.inf, None, [], 0.
    state = folder / "resume.pt"
    batches = minibatches(c.n_train, c.batch, c.steps, shuffle, device)
    if state.exists():
        r = torch.load(state, weights_only=True, map_location="cpu")
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        coll.set_state(r["coll"])
        history, weights, best = r["history"], r["weights"], r["best"]
        seconds = history[-1]["seconds"]
        # Odtwarzamy tylko tanie permutacje indeksów, bez aktualizacji sieci.
        for _ in history:
            next(batches)
        print(f"  Wznowienie po bloku {len(history)}", flush=True)

    for block in range(len(history) + 1, c.epochs + 1):
        sync(device)
        start = time.perf_counter()
        model.train()
        train_sum = torch.zeros((), device=device)
        indices = next(batches)
        for idx in indices:
            opt.zero_grad(set_to_none=True)
            if sup:
                loss = (model(f[idx], q) - target[idx]).square().mean()
            else:
                x = torch.rand(c.batch, c.q, 1, device=device, generator=coll)
                loss = physics_loss(model, f[idx], a[idx], x, c.boundary_lambda)
            loss.backward()
            opt.step()
            train_sum += loss.detach()
        model.eval()
        with torch.set_grad_enabled(not sup):
            if sup:
                vl = (model(fv, q) - exact_solution(av, q)).square().mean().item()
            else:
                vl = 0.
                for i in range(0, c.n_val, c.batch):
                    s = slice(i, i + c.batch)
                    part = physics_loss(model, fv[s], av[s], xv[s], c.boundary_lambda, False)
                    vl += part.item() * len(av[s]) / c.n_val
        if not math.isfinite(vl):
            raise FloatingPointError(f"{key(c)} blok {block}: strata jest NaN lub nieskończona")
        if vl < best:
            best, weights = vl, copy.deepcopy(model.state_dict())
        sync(device)
        seconds += time.perf_counter() - start
        # W PI rozwiązanie dokładne jest wyłącznie wskaźnikiem diagnostycznym.
        with torch.no_grad():
            err = relative_l2(model(fv, q), exact_solution(av, q)).mean().item()
        history.append(dict(block=block, updates=block*c.steps, seconds=seconds,
                            train_loss=train_sum.item()/c.steps, val_loss=vl, val_l2=err))
        if block == 1 or block % 25 == 0 or block == c.epochs:
            print(f"  {block}/{c.epochs}  wal. L2={err:.3%}  {seconds:.2f} s", flush=True)
        if block % c.checkpoint == 0:
            atomic(state, dict(model=model.state_dict(), opt=opt.state_dict(),
                               coll=coll.get_state(), history=history, weights=weights, best=best))

    chosen = min(history, key=lambda row: row["val_loss"])
    atomic(folder / "best.pt", {k: v.cpu() for k, v in weights.items()})
    save_csv(folder / "history.csv", history)
    atomic(folder / "done.json", dict(**asdict(c), run=key(c), best_block=chosen["block"],
           val_l2=chosen["val_l2"], val_loss=chosen["val_loss"], seconds=seconds,
           seconds_best=chosen["seconds"], updates=history[-1]["updates"],
           parameters=sum(p.numel() for p in model.parameters())))
    state.unlink(missing_ok=True)


SCALES = [.1, .25, .5, 1., 2., 4., 8.]


@torch.no_grad()
def test(c, folder, device):
    model = DeepONet(c).to(device)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    model.eval()
    rng = torch.Generator().manual_seed(c.data_seed + 2)
    a = torch.randn(c.n_test, 10, generator=rng)[:, :c.k].to(device)
    sensors = torch.linspace(0, 1, c.m, device=device)
    q = torch.linspace(0, 1, c.q, device=device)

    def predict(coefs):
        return model(evaluate_source(coefs, sensors), q)

    pred, truth = predict(a), exact_solution(a, q)
    errors = relative_l2(pred, truth)
    metrics = dict(test_l2=errors.mean().item(), median=errors.quantile(.5).item(),
                   p90=errors.quantile(.9).item(), rmse=(pred-truth).square().mean().sqrt().item(),
                   boundary=pred[:, [0,-1]].abs().mean().item())
    scale = []
    for alpha in SCALES:
        err = relative_l2(predict(alpha*a), alpha*truth)
        scale.append(dict(alpha=alpha, rel_l2=err.mean().item()))
    # Rzut na wymuszony sinus. Pozostałe składowe mierzy dodatkowo błąd L².
    pure = torch.eye(20, device=device)
    waves = evaluate_source(pure, q)
    y, u = predict(pure), exact_solution(pure, q)
    gain = (y*waves).sum(1) / waves.square().sum(1)
    e = relative_l2(y, u)
    rmse = (y-u).square().mean(1).sqrt()
    modes = [dict(k=i+1, rel_l2=e[i].item(), rmse=rmse[i].item(), gain=gain[i].item(),
                  exact_gain=1/(math.pi*(i+1))**2) for i in range(20)]
    atomic(folder / "test.json", dict(metrics=metrics, scale=scale, modes=modes))


def execute(profile, root, device):
    base, seeds, ps, widths, depths, sizes = plan(profile)
    torch.set_num_threads(base.threads)
    root.mkdir(exist_ok=True, parents=True)
    spec = dict(version=1, profile=profile, base=asdict(base), seeds=seeds, ps=ps,
                widths=widths, depths=depths, sizes=sizes, scales=SCALES,
                torch=str(torch.__version__), device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else
                (platform.processor() or platform.machine()), system=platform.system())
    manifest = root / "plan.json"
    if manifest.exists() and read(manifest) != spec:
        raise RuntimeError("Inna konfiguracja lub sprzęt. Użyj innego katalogu --out.")
    atomic(manifest, spec)
    print(f"{profile} | {spec['hardware']} | {root}", flush=True)
    if device.type == "cuda":
        # Rozgrzewka CUDA poza pomiarem czasu.
        warm = DeepONet(base).to(device)
        sample = torch.randn(base.batch, base.k, device=device)
        x = torch.rand(base.batch, base.q, 1, device=device)
        s = torch.linspace(0, 1, base.m, device=device)
        physics_loss(warm, evaluate_source(sample, s), sample, x, 10.).backward()
        sync(device)
        del warm
    seen = set()
    groups = {}

    def series(group, cfg):
        rows = []
        for seed in seeds:
            c = replace(cfg, seed=seed)
            name = key(c)
            folder = root / "runs" / name
            folder.mkdir(exist_ok=True, parents=True)
            if name not in seen:
                seen.add(name)
                if not (folder / "done.json").exists():
                    print(f"[{len(seen)}] {group} | {name}", flush=True)
                    train(c, folder, max(sizes), device)
                else:
                    print(f"[{len(seen)}] gotowe | {name}", flush=True)
            rows.append(read(folder / "done.json"))
            groups.setdefault(group, []).append(name)
        return float(np.mean([r["val_l2"] for r in rows]))

    # Punkt odniesienia z notebooka, przy wspólnym K=5.
    ref = replace(base, width=128, depth=3, latent=64) if profile == "full" else base
    scores = {}
    for k in (5, 10):
        for p in ps:
            scores[k,p] = series("01", replace(ref, k=k, latent=p))
    p = min(ps, key=lambda x: scores[5,x])
    arch = {}
    for w in widths:
        for d in depths:
            arch[w,d] = series("02", replace(ref, latent=p, width=w, depth=d))
    w, d = min(arch, key=arch.get)
    tuned = replace(ref, width=w, depth=d, latent=p)
    # Nie używamy testu przy żadnym wyborze hiperparametrów.
    series("baseline", ref)
    series("tuned", tuned)
    for n in sizes:
        for method in ("supervised", "physics"):
            series("03", replace(base, n_train=n, method=method))
    for method in ("supervised", "physics"):
        series("main", replace(base, method=method))
        series("hard", replace(base, method=method, hard_bc=True))
    for name in sorted(set(sum([groups[g] for g in ("baseline","tuned","03","main","hard")], []))):
        folder = root / "runs" / name
        if not (folder / "test.json").exists():
            r = read(folder / "done.json")
            test(Config(**{k:r[k] for k in asdict(base)}), folder, device)
    atomic(root / "groups.json", dict(groups=groups, tuned=asdict(tuned), runs=len(seen)))
    print(f"Gotowe treningi: {len(seen)}. Wybrano P={p}, szerokość={w}, głębokość={d}.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["full","smoke"], default="full")
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "wyniki")
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve() / args.profile
    if not args.plots_only:
        dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        execute(args.profile, root, torch.device(dev))
    if not args.train_only:
        from wykresy import render
        render(root)


if __name__ == "__main__":
    main()
