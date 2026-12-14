"""Figure 1: cross-entropy by context length for the corpus and for listeners."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, TEXT, TEXT2, GRID = "#2b5fd9", "#8e44ad", "#191919", "#666666", "#e6e6e6"

def rows(p): return list(csv.DictReader(open(ROOT / p)))

ng = {int(r["order"]): float(r["bits_per_note"]) for r in rows("results/ngram_heldout.csv") if r["smoothing"] == "kn"}
nn = {int(r["window"]): float(r["bits_per_note"]) for r in rows("results/neural_heldout.csv") if r["variant"] == "reg"}
beh = rows("results/behavioral.csv")
def beh_series(exp, prefix, key):
    out = {}
    for r in beh:
        if r["experiment"] == exp and r["condition"] == "all" and r["model"].startswith(prefix):
            out[int(r["model"].rsplit(key, 1)[1])] = -float(r["mean_logp"])
    return out
idyom = {r["experiment"]: -float(r["mean_logp"]) for r in beh
         if r["condition"] == "all" and r["model"] == "idyom hp unlinked (authors)"}

panels = [("Held-out Essen melodies\n(n = 846)", ng, nn, None),
          ("Listener responses, Experiment 1\n(Fogel et al. 2015; n = 2,239)", beh_series("exp1", "ngram-kn-", "-"), beh_series("exp1", "neural-reg-w", "w"), "exp1"),
          ("Listener responses, Experiment 2\n(Morgan et al. 2019; n = 2,248)", beh_series("exp2", "ngram-kn-", "-"), beh_series("exp2", "neural-reg-w", "w"), "exp2")]

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharex=True)
for ax, (title, g, n, exp) in zip(axes, panels):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=10)
    for spine in ["top", "right"]: ax.spines[spine].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    xs_g = sorted(g); xs_n = sorted(n)
    ax.plot(xs_g, [g[x] for x in xs_g], color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.2, label="Kneser-Ney n-gram")
    ax.plot(xs_n, [n[x] for x in xs_n], color=ORANGE, lw=2, marker="s", ms=5, mec="white", mew=1.2, label="Fixed-window neural network")
    ax.text(xs_g[-1] + 0.2, g[xs_g[-1]], "n-gram", color=BLUE, va="center", fontsize=9)
    ax.text(xs_n[-1] + 0.2, n[xs_n[-1]], "neural", color=ORANGE, va="center", fontsize=9)
    if exp:
        ref = g[1]
        ax.axhline(ref, color=TEXT2, lw=0.8, ls=(0, (3, 3)), label="One-note n-gram (reference)")
        ax.axhline(idyom[exp], color=TEXT2, lw=0.8, ls=(0, (1, 2)), label="IDyOM (best configuration)")
        ax.set_ylim(3.25, 4.3)
    else:
        ax.set_ylim(2.3, 3.8)
    ax.set_xticks(range(0, 9)); ax.set_xlim(-0.3, 9.3)
    ax.set_xlabel("Notes of context")
axes[0].set_ylabel("Cross-entropy (bits per note)")
axes[0].annotate("continued improvement", xy=(7, nn[6]), xytext=(3.6, 2.95), color=TEXT2, fontsize=8.5,
                 arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
axes[1].annotate("no improvement beyond one note", xy=(4, panels[1][2][4]), xytext=(3.3, 3.40), color=TEXT2, fontsize=8.5,
                 arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.7))
fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, columnspacing=1.4, handlelength=2.2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Prediction error by context length: melodies vs. listener responses",
             x=0.01, ha="left", fontsize=15, color=TEXT, y=1.0)
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
out = ROOT / "results/figure_context.png"
fig.savefig(out, dpi=200, facecolor="white"); fig.savefig(out.with_suffix(".pdf"), facecolor="white")
print("wrote", out)
