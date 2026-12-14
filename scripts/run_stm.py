"""Score long-term models, short-term models and their mixtures against listeners."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.ngram import NGramModel
from src.zoo import neural_reg
from src.stm import ShortTermModel, Mixture
from src.idyom import IdyomBaseline
from src.behavioral import load_cloze, evaluate, per_stem_logp

seqs = [m["rel"] for m in load()]
vocab = {x for s in seqs for x in s}
ltms = {"ngram-kn-1": NGramModel(1, "kn").fit(seqs),
        "ngram-kn-3": NGramModel(3, "kn").fit(seqs),
        "neural-reg-w4": neural_reg(4).fit(seqs)}
stms = {"stm-pitch-2": ShortTermModel(2, "pitch", vocab),
        "stm-interval-1": ShortTermModel(1, "interval", vocab),
        "stm-interval-2": ShortTermModel(2, "interval", vocab)}
idyom = IdyomBaseline("idyom hp unlinked")

models = dict(ltms); models.update(stms)
for ln, l in ltms.items():
    for sn, s in stms.items():
        for bias in (1.0, 2.0):
            models[f"{ln} + {sn} (b={bias:g})"] = Mixture([l, s], bias)
models["idyom hp unlinked (authors)"] = idyom

rng = np.random.default_rng(0); B = 10_000
rows, boots = [], []
for exp in ["exp1", "exp2"]:
    stims = load_cloze(Path(f"data/processed/cloze_{exp}.csv")); sids = sorted(stims)
    per = {n: per_stem_logp(m, stims) for n, m in models.items()}
    S = {n: np.array([per[n][s][0] for s in sids]) for n in models}; N = np.array([per["ngram-kn-1"][s][1] for s in sids])
    idx = rng.integers(0, len(sids), size=(B, len(sids)))
    def gap(a, b):
        d = (S[a][idx].sum(1) - S[b][idx].sum(1)) / N[idx].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5]); obs = (S[a].sum() - S[b].sum()) / N.sum()
        p = 2 * min((d <= 0).mean(), (d >= 0).mean()); w = wilcoxon(S[a] / N, S[b] / N).pvalue
        return obs, lo, hi, max(p, 1 / B), w, int(((S[a] - S[b]) > 0).sum())
    for n, m in models.items():
        r = evaluate(m, stims); rows.append({"experiment": exp, "model": n, **r})
        print(f"{exp} {n:42s} logp {r['mean_logp']:7.3f}  top1 {r['top1_match']:.2f}")
    print()
    for n in models:
        if " + " in n:
            ltm = n.split(" + ")[0]
            for label, a, b in [(f"{n} minus {ltm}", n, ltm), (f"idyom minus {n}", "idyom hp unlinked (authors)", n)]:
                obs, lo, hi, p, w, k = gap(a, b)
                boots.append({"experiment": exp, "comparison": label, "diff_bits": round(obs, 3), "ci_low": round(lo, 3),
                              "ci_high": round(hi, 3), "p_bootstrap": round(p, 4), "wilcoxon_p": f"{w:.2e}", "stems_favouring_first": k})
                print(f"{exp} {label:70s} {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f} stems {k}/90")
    print()
with open("results/stm.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
with open("results/stm_bootstrap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=boots[0].keys()); w.writeheader(); w.writerows(boots)
