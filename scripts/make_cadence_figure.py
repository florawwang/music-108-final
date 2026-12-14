"""Figure 2: listener curves split by stem type (cadence vs non-cadence)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEXT, TEXT2, GRID = "#2b5fd9", "#8e44ad", "#191919", "#666666", "#e6e6e6"
rows = list(csv.DictReader(open(ROOT / "results/cadence.csv")))

def series(exp, cond, prefix, key):
    return {int(r["model"].rsplit(key, 1)[1]): -float(r["mean_logp"]) for r in rows
            if r["experiment"] == exp and r["condition"] == cond and r["model"].startswith(prefix)}
def one(exp, cond, model):
    return [-float(r["mean_logp"]) for r in rows if r["experiment"] == exp and r["condition"] == cond and r["model"] == model][0]
def tonic(exp, cond):
    return [float(r["tonic_share"]) for r in rows if r["experiment"] == exp and r["condition"] == cond][0]

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
EXPS = [("exp1", "Experiment 1 (Fogel et al. 2015)"), ("exp2", "Experiment 2 (Morgan et al. 2019)")]
CONDS = [("AC", "Cadence openings"), ("NC", "Non-cadence openings")]
for i, (exp, elabel) in enumerate(EXPS):
    for j, (cond, clabel) in enumerate(CONDS):
        ax = axes[i][j]
        g, n = series(exp, cond, "ngram-kn-", "-"), series(exp, cond, "neural-reg-w", "w")
        ax.set_title(f"{clabel}, {elabel}\nTonic sung in {tonic(exp, cond):.0%} of responses", loc="left", fontsize=10, color=TEXT, pad=8)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        xg, xn = sorted(g), sorted(n)
        ax.plot(xg, [g[x] for x in xg], color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.2, label="Kneser-Ney n-gram")
        ax.plot(xn, [n[x] for x in xn], color=ORANGE, lw=2, marker="s", ms=5, mec="white", mew=1.2, label="Fixed-window neural network")
        ax.text(xg[-1] + 0.2, g[xg[-1]], "n-gram", color=BLUE, va="center", fontsize=9)
        ax.text(xn[-1] + 0.2, n[xn[-1]], "neural", color=ORANGE, va="center", fontsize=9)
        ax.axhline(g[1], color=TEXT2, lw=0.8, ls=(0, (3, 3)), label="One-note n-gram (reference)")
        ax.axhline(one(exp, cond, "idyom hp unlinked (authors)"), color=TEXT2, lw=0.8, ls=(0, (1, 2)), label="IDyOM (best configuration)")
        ax.set_xticks(range(0, 9)); ax.set_xlim(-0.3, 9.3)
        ax.set_ylim((2.75, 3.65) if cond == "AC" else (3.4, 4.95))
        if i == 1: ax.set_xlabel("Notes of context")
        if j == 0: ax.set_ylabel("Cross-entropy (bits per response)")
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Listener prediction by opening type",
             x=0.01, ha="left", fontsize=15, color=TEXT, y=0.995)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
out = ROOT / "results/figure_cadence.png"
fig.savefig(out, dpi=200, facecolor="white"); fig.savefig(out.with_suffix(".pdf"), facecolor="white"); print("wrote", out)
