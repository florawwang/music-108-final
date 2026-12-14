"""Listener evaluation split by opening type (cadence vs non-cadence), with bootstraps."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.ngram import NGramModel
from src.zoo import neural_reg
from src.idyom import IdyomBaseline
from src.behavioral import load_cloze, evaluate, per_stem_logp

seqs = [m["rel"] for m in load()]
models = {f"ngram-kn-{k}": [NGramModel(k, "kn").fit(seqs)] for k in range(0, 6)}
for w in [1, 2, 3, 4, 6, 8]:
    models[f"neural-reg-w{w}"] = [neural_reg(w, seed=s).fit(seqs) for s in range(3)]
models["idyom hp unlinked (authors)"] = [IdyomBaseline("idyom hp unlinked")]
REF = "ngram-kn-1"
rng = np.random.default_rng(0); B = 10_000
rows, boots = [], []
for exp in ["exp1", "exp2"]:
    allstims = load_cloze(Path(f"data/processed/cloze_{exp}.csv"))
    for cond in ["AC", "NC"]:
        stims = {k: v for k, v in allstims.items() if v["condition"] == cond}; sids = sorted(stims)
        tonic = sum(c for s in stims.values() for m, c in s["responses"].items() if (m - s["tonic_pc"]) % 12 == 0) / sum(sum(s["responses"].values()) for s in stims.values())
        per = {n: [per_stem_logp(m, stims) for m in fits] for n, fits in models.items()}
        S = {n: np.array([np.mean([p[s][0] for p in per[n]]) for s in sids]) for n in models}
        N = np.array([per[REF][0][s][1] for s in sids]); idx = rng.integers(0, len(sids), size=(B, len(sids)))
        for n, fits in models.items():
            r = evaluate(fits[0], stims); r["mean_logp"] = round(S[n].sum() / N.sum(), 3)
            rows.append({"experiment": exp, "condition": cond, "tonic_share": round(tonic, 3), "model": n, **r})
            d = (S[n][idx].sum(1) - S[REF][idx].sum(1)) / N[idx].sum(1)
            lo, hi = np.percentile(d, [2.5, 97.5]); obs = (S[n].sum() - S[REF].sum()) / N.sum()
            p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)
            w = wilcoxon(S[n] / N, S[REF] / N).pvalue if n != REF else 1.0
            boots.append({"experiment": exp, "condition": cond, "comparison": f"{n} minus {REF}", "diff_bits": round(obs, 3),
                          "ci_low": round(lo, 3), "ci_high": round(hi, 3), "p_bootstrap": round(p, 4), "wilcoxon_p": f"{w:.2e}",
                          "stems_favouring_model": int(((S[n] - S[REF]) > 0).sum()), "n_stems": len(sids)})
            print(f"{exp} {cond} (tonic {tonic:.2f}) {n:28s} logp {r['mean_logp']:7.3f} top1 {r['top1_match']:.2f} | vs {REF}: {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f}")
        print()
with open("results/cadence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
with open("results/cadence_bootstrap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=boots[0].keys()); w.writeheader(); w.writerows(boots)
