"""Kontrola kompletności eksperymentów. Wymaga jedynie standardowej biblioteki."""
import argparse
import csv
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, what):
    if not ok:
        raise ValueError(f"Błąd kontroli: {what}")


def check(root, profile):
    p = load(root / "plan.json")
    info = load(root / "groups.json")
    base, groups, seeds = p["base"], info["groups"], p["seeds"]
    n = len(seeds)
    require(p["profile"] == profile, profile)
    if profile == "full":
        require(base["epochs"] * base["steps"] == 4000 and n == 3, "pełny budżet")
    expected = {"01":2*len(p["ps"]), "02":len(p["widths"])*len(p["depths"]),
                "03":2*len(p["sizes"]), "baseline":1, "tuned":1, "main":2, "hard":2}
    for group, k in expected.items():
        require(len(set(groups[group])) == k*n, group)
    runs = set(sum(groups.values(), []))
    require(len(runs) == info["runs"], "liczba treningów")
    scored = set(sum((groups[g] for g in ("03","main","hard","baseline","tuned")), []))
    for run in runs:
        folder = root / "runs" / run
        row = load(folder / "done.json")
        require(row["updates"] == base["epochs"]*base["steps"] and row["seed"] in seeds, run)
        require((folder / "best.pt").stat().st_size>0, run)
        with (folder / "history.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        require(len(history)==base["epochs"],run)
        require(all(math.isfinite(float(v)) for h in history for v in h.values()),run)
        require(row["val_loss"]==min(float(h["val_loss"]) for h in history),run)
        if run in scored:
            t = load(folder / "test.json")
            require([v["k"] for v in t["modes"]]==list(range(1,21)),run)
            require([v["alpha"] for v in t["scale"]]==p["scales"],run)
            require(all(math.isfinite(v) for v in t["metrics"].values()),run)
            if row["hard_bc"]:
                require(t["metrics"]["boundary"] == 0.,run)
    out = root / "raport"
    for fig in ["01_P","02_architektura","03_dane","05_czas","07_amplituda","08_mody","B_brzegi","C_widmo"]:
        for ext,header in [(".pdf",b"%PDF"),(".png",b"\x89PNG")]:
            with (out / (fig+ext)).open("rb") as f:
                require(f.read(4)==header,fig+ext)
    for table, count in {"01_P":expected["01"],"02_architektura":expected["02"],"03_dane":expected["03"],
                         "05_czas":2*base["epochs"],"07_amplituda":2*len(p["scales"]),
                         "08_C_mody":40,"B_brzegi":4,"strojenie":2,"treningi":len(runs)}.items():
        with (out / (table+".csv")).open(encoding="utf-8") as f:
            require(len(list(csv.DictReader(f)))==count,table)
    require((out / "podsumowanie.txt").stat().st_size>0,"podsumowanie")
    print(f"OK | {profile} | {len(runs)} treningów | 8 wykresów PNG i PDF | {out}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent / "wyniki")
    parser.add_argument("--profile",choices=["full","smoke"],default="full")
    args=parser.parse_args()
    check(args.out.resolve()/args.profile,args.profile)
