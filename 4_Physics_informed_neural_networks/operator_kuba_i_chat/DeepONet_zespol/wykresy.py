"""Raport z zapisanych wyników. Odtwarzanie przez run.py --plots-only."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = {"supervised": ("Supervised", "#185ea8"), "physics": ("PI-DeepONet", "#c64917")}


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(v):
    x = np.asarray(v, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x)>1 else 0.


def subset(rows, **filters):
    return [r for r in rows if all(r[k] == v for k,v in filters.items())]


def aggregate(rows, keys, metrics):
    data = {}
    for r in rows:
        data.setdefault(tuple(r[k] for k in keys), []).append(r)
    result = []
    for group, values in data.items():
        row = dict(zip(keys,group), repeats=len(values))
        for metric in metrics:
            row[metric], row[metric+"_sd"] = stats([r[metric] for r in values])
        result.append(row)
    return result


def line(ax, rows, x, y, label, color, mult=1.):
    rows = sorted(rows, key=lambda r:r[x])
    err = [r[y+"_sd"]*mult for r in rows]
    if y+"_min" in rows[0]:
        err = [[(r[y]-r[y+"_min"])*mult for r in rows],
               [(r[y+"_max"]-r[y])*mult for r in rows]]
    ax.errorbar([r[x] for r in rows], [r[y]*mult for r in rows],
                yerr=err, label=label, color=color,
                marker="o", ms=4.5, capsize=3, elinewidth=1.1, lw=2)


def methods(ax, rows, x, y, mult=1.):
    for method, (label,color) in METHODS.items():
        line(ax, subset(rows, method=method), x, y, label, color, mult)


def logx(ax, values):
    ax.set_xscale("log")
    ax.set_xticks(values, [f"{v:g}".replace(".",",") for v in values], fontsize=9)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def render(root):
    root = Path(root)
    info, plan = load(root / "groups.json"), load(root / "plan.json")
    groups, base = info["groups"], plan["base"]
    out = root / "raport"
    out.mkdir(exist_ok=True)
    records, histories, scales, modes = {}, [], [], []
    names = sorted(set(sum(groups.values(), [])))
    assert len(names)==info["runs"]
    for name in names:
        folder = root / "runs" / name
        row = load(folder / "done.json")
        records[name] = row
        if name in groups["main"]:
            with (folder / "history.csv").open(encoding="utf-8") as f:
                histories.append((row, list(csv.DictReader(f))))
        if (folder / "test.json").exists():
            test = load(folder / "test.json")
            row.update(test["metrics"])
            if name in groups["main"]:
                for dest, key in [(scales,"scale"),(modes,"modes")]:
                    dest.extend(dict(method=row["method"],seed=row["seed"],**r) for r in test[key])

    def rows(group):
        return [records[n] for n in groups[group]]

    allrows = list(records.values())
    fields = list(dict.fromkeys(k for r in allrows for k in r))
    write(out/"treningi.csv", [{k:r.get(k,"") for k in fields} for r in allrows])
    write(out/"mody_seedy.csv", modes)
    write(out/"amplitudy_seedy.csv", scales)
    a = aggregate(rows("01"), ["k","latent"], ["val_l2","seconds"])
    b = aggregate(rows("02"), ["width","depth"], ["val_l2","seconds"])
    c = aggregate(rows("03"), ["method","n_train"], ["test_l2","seconds","updates"])
    amp = aggregate(scales, ["method","alpha"], ["rel_l2"])
    freq = aggregate(modes, ["method","k"], ["rel_l2","rmse","gain","exact_gain"])
    for row in freq:
        sample = subset(modes, method=row["method"], k=row["k"])
        for metric in ("rel_l2", "rmse"):
            row[metric+"_min"] = min(r[metric] for r in sample)
            row[metric+"_max"] = max(r[metric] for r in sample)
    main = aggregate(rows("main")+rows("hard"), ["method","hard_bc"],
                     ["test_l2","boundary","seconds","seconds_best","median","p90"])
    tuning = aggregate([dict(variant=g,**r) for g in ("baseline","tuned") for r in rows(g)],
                       ["variant","latent","width","depth"], ["val_l2","test_l2","seconds"])
    for name, data in [("01_P",a),("02_architektura",b),("03_dane",c),("07_amplituda",amp),
                       ("08_C_mody",freq),("B_brzegi",main),("strojenie",tuning)]:
        write(out/(name+".csv"), data)
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.labelcolor":"#19344c","axes.titlecolor":"#123450",
                         "axes.titleweight":"bold","axes.titlepad":10,
                         "font.size":11,"legend.frameon":False,"pdf.fonttype":42})
    desc = (f"K = {base['k']}   ·   P = {base['latent']}   ·   "
            f"MLP {base['depth']} × {base['width']}   ·   N = {base['n_train']}")
    n = len(plan["seeds"])
    smoke = "TEST TECHNICZNY   /   " if plan["profile"]=="smoke" else ""

    def canvas(title, subtitle, count=1):
        fig, axs = plt.subplots(1,count,figsize=(12.8 if count==2 else 9.5,5.7),squeeze=False)
        fig.subplots_adjust(left=.095 if count==2 else .12, right=.965, top=.755, bottom=.16, wspace=.28)
        fig.text(.055,.91,smoke+title,weight="bold",fontsize=15,color="#123450")
        fig.text(.055,.85,subtitle,fontsize=10,color="#495e72")
        for ax in axs[0]:
            ax.grid(alpha=.21)
            ax.set_axisbelow(True)
        return fig, axs[0]

    def finish(fig,name):
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            if h:
                ax.legend(fontsize=10, facecolor="white", framealpha=.88, frameon=True,
                          edgecolor="none",loc="best")
        for ext in ["png","pdf"]:
            fig.savefig(out/(name+"."+ext),dpi=180,bbox_inches="tight",pad_inches=.18)
        plt.close(fig)

    spread = f"Średnia ± odchylenie standardowe dla {n} inicjalizacji"
    fig,(ax,) = canvas("01   Wymiar wektorów branch i trunk", f"Supervised   ·   {spread}")
    for k,color in [(5,"#1468ab"),(10,"#8b459e")]:
        line(ax,subset(a,k=k),"latent","val_l2",f"K = {k}",color,100)
    ax.set(xlabel="Wymiar P", ylabel="Względny błąd walidacyjny L² [%]")
    logx(ax,plan["ps"])
    finish(fig,"01_P")

    fig,axs = canvas("02   Architektura sieci nadzorowanej",
                     f"K = 5   ·   P = {info['tuned']['latent']}   ·   Średnia dla {n} inicjalizacji",2)
    for ax,metric,title in zip(axs,["val_l2","seconds"],["Błąd walidacyjny L² [%]","Czas treningu [s]"]):
        matrix = np.array([[subset(b,width=w,depth=d)[0][metric] for w in plan["widths"]]
                           for d in plan["depths"]])*(100 if metric=="val_l2" else 1)
        ax.grid(False)
        im = ax.imshow(matrix,cmap="Blues",aspect="auto",vmin=matrix.min()*.9)
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,f"{v:.3g}",ha="center",va="center",color="white" if im.norm(v)>.56 else "#123450")
        ax.set_xticks(range(len(plan["widths"])),plan["widths"])
        ax.set_yticks(range(len(plan["depths"])),plan["depths"])
        ax.set(title=title,xlabel="Szerokość warstwy",ylabel="Liczba warstw ukrytych")
    finish(fig,"02_architektura")

    fig,(ax,) = canvas("03   Liczba funkcji treningowych",
                       f"{base['steps']*base['epochs']} aktualizacji na trening   ·   {spread}")
    methods(ax,c,"n_train","test_l2",100)
    logx(ax,plan["sizes"])
    ax.set(xlabel="Liczba funkcji N", ylabel="Względny błąd testowy L² [%]")
    finish(fig,"03_dane")

    fig,(ax,) = canvas("05   Dokładność w czasie",desc+f"   ·   Półprzezroczyste linie pokazują {n} przebiegi")
    curves = []
    for method,(label,color) in METHODS.items():
        selected = [(r,h) for r,h in histories if r["method"]==method]
        for r,h in selected:
            x = [float(t["seconds"]) for t in h]
            y = [float(t["val_l2"])*100 for t in h]
            ax.plot(x,y,color=color,lw=1,alpha=.27)
        # Każdy punkt porównuje modele po tej samej liczbie kroków.
        times, errs = [], []
        for same_step in zip(*(h for r,h in selected)):
            tm,ts = stats([float(t["seconds"]) for t in same_step])
            e,sd = stats([float(t["val_l2"]) for t in same_step])
            times.append(tm)
            errs.append(100*e)
            curves.append(dict(method=method,updates=same_step[0]["updates"],
                               seconds=tm,seconds_sd=ts,val_l2=e,val_l2_sd=sd))
        ax.plot(times,errs,color=color,lw=1.8,label=label+" (średnia)")
    write(out/"05_czas.csv",curves)
    ax.set(xscale="log",yscale="log",xlabel="Czas treningu z walidacją [s]",
           ylabel="Względny błąd walidacyjny L² [%]")
    finish(fig,"05_czas")

    fig,(ax,) = canvas("07   Skalowanie amplitudy źródła",desc+"   ·   "+str(n)+" inicjalizacje")
    methods(ax,amp,"alpha","rel_l2",100)
    logx(ax,plan["scales"])
    ax.axvline(1,ls=":",color="#455666",zorder=0)
    ax.set(xlabel="Mnożnik α w źródle αf(x)",ylabel="Względny błąd testowy L² [%]")
    finish(fig,"07_amplituda")

    def spectral_axes(ax):
        ax.axvspan(base["k"]+.5,20.5,color="#eeeaf8",zorder=-2)
        ax.axvline(base["k"]+.5,ls="--",color="#71628a",lw=1)
        ax.set_xlim(.5,20.5)
        ax.set_xticks([1,3,5,7,9,11,13,15,17,19])
        ax.set_xlabel("Numer modu k")

    fig,axs = canvas("08   Odpowiedź na pojedynczy sinus",
                     f"f(x) = sin(kπx)   ·   Fioletowe tło oznacza k > {base['k']}   ·   Średnia i zakres min–max dla {n} inicjalizacji",2)
    for ax,metric,title,factor in zip(axs,["rel_l2","rmse"],["Względny błąd L² [%]","RMSE rozwiązania"],[100,1]):
        spectral_axes(ax)
        methods(ax,freq,"k",metric,factor)
        ax.set_title(title)
        ax.set_yscale("log")
    finish(fig,"08_mody")

    fig,axs = canvas("B   Dokładne wymuszenie warunków brzegowych",
                     f"Porównanie z predykcją x(1−x) · sieć(f, x)   ·   {spread}",2)
    for ax,metric,title,factor in zip(axs,["test_l2","boundary"],
                                       ["Błąd testowy L² [%]","Średnia z |û(0)| i |û(1)|"],[100,1]):
        for i,(method,(label,color)) in enumerate(METHODS.items()):
            data = sorted(subset(main,method=method),key=lambda r:r["hard_bc"])
            values = [r[metric]*factor for r in data]
            bars = ax.bar(np.arange(2)+(i-.5)*.36,values,width=.34,color=color,label=label,
                          yerr=[r[metric+"_sd"]*factor for r in data],capsize=4)
            for bar,val in zip(bars,values):
                if val==0:
                    ax.annotate("0",(bar.get_x()+bar.get_width()/2,0),xytext=(0,5),
                                textcoords="offset points",ha="center")
        ax.set_xticks([0,1],["Standardowe","Wymuszone"])
        ax.set_title(title)
        ax.set_ylim(0,ax.get_ylim()[1]*1.3)
    finish(fig,"B_brzegi")

    fig,(ax,) = canvas("C   Widmo odwrotnego laplasjanu",
                       "Rzut predykcji na wymuszony sinus   ·   Fioletowe tło oznacza mody spoza treningu")
    spectral_axes(ax)
    k = np.arange(1,21)
    ax.plot(k,1/(np.pi*k)**2,color="#1e2732",ls="--",lw=2,label="Dokładne 1/(kπ)²")
    methods(ax,freq,"k","gain")
    ax.set_yscale("symlog",linthresh=1e-4)
    ax.axhline(0,color="#505c6b",lw=.8)
    ax.set_ylabel("Współczynnik projekcji (ze znakiem)")
    finish(fig,"C_widmo")

    text = ["DeepONet   /   "+smoke+plan["profile"],"",
            f"Ukończone treningi: {len(names)}. Liczba inicjalizacji: {n}.",
            f"Sprzęt: {plan['hardware']}. PyTorch: {plan['torch']}.",
            "Błędy to średnie względne L² ± odchylenie standardowe między inicjalizacjami.",
            "", "Strojenie nadzorowane na K = 5"]
    for r in tuning:
        text.append(f"{r['variant']}  P={r['latent']}, W={r['width']}, D={r['depth']}   "
                    f"walidacja {r['val_l2']:.2%}   test {r['test_l2']:.2%} ± {r['test_l2_sd']:.2%}")
    text.extend(["","Porównanie przy wspólnej architekturze",desc])
    for r in main:
        text.append(f"{r['method']}  hard_bc={r['hard_bc']}   test {r['test_l2']:.2%} ± "
                    f"{r['test_l2_sd']:.2%}   czas {r['seconds']:.2f} ± {r['seconds_sd']:.2f} s")
    (out/"podsumowanie.txt").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("\n".join(text),flush=True)
    print(f"Raport: {out}",flush=True)
