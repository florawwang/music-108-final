"""Stem-level bootstrap of the one-note model's advantage over every other model."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.zoo import ngram_models, WINDOWS, neural_plain, neural_reg
from src.idyom import IdyomBaseline, FILES as IDYOM_FILES
from src.behavioral import load_cloze, per_stem_logp, PublishedLogProbs

rng = np.random.default_rng(0)
B = 10_000
seqs = [m["rel"] for m in load()]
REF = "ngram-kn-1"

models = {name: [m] for name, m in ngram_models(seqs).items()}
for w in WINDOWS:
    models[f"neural-plain-w{w}"] = [neural_plain(w, seed=s).fit(seqs) for s in range(3)]
    models[f"neural-reg-w{w}"] = [neural_reg(w, seed=s).fit(seqs) for s in range(3)]
for name in IDYOM_FILES:
    models[f"{name} (authors)"] = [IdyomBaseline(name)]
models["temperley (authors)"] = [PublishedLogProbs("data/raw/osf_wgz9t/code/Temperley_logProbabilities.csv", "t")]

rows = []
for exp in ["exp1", "exp2"]:
    stims = load_cloze(Path(f"data/processed/cloze_{exp}.csv"))
    sids = sorted(stims)
    S, N = {}, None
    for name, fits in models.items():
        per = [per_stem_logp(m, stims) for m in fits]
        S[name] = np.array([np.mean([p[s][0] for p in per]) for s in sids])
        N = np.array([per[0][s][1] for s in sids])
    idx = rng.integers(0, len(sids), size=(B, len(sids)))
    ref_boot = S[REF][idx].sum(1) / N[idx].sum(1)
    for name in models:
        if name == REF:
            continue
        diff_obs = S[REF].sum() / N.sum() - S[name].sum() / N.sum()
        boot = ref_boot - S[name][idx].sum(1) / N[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_boot = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        w = wilcoxon(S[REF] / N, S[name] / N)
        rows.append({"experiment": exp, "comparison": f"{REF} minus {name}", "diff_bits": round(diff_obs, 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3), "p_bootstrap": round(max(p_boot, 1 / B), 4),
                     "wilcoxon_p": f"{w.pvalue:.2e}", "stems_favouring_ref": int(((S[REF] - S[name]) > 0).sum()), "n_stems": len(sids)})
        r = rows[-1]
        print(f"{exp} {r['comparison']:34s} diff {r['diff_bits']:+.3f} bits  95% CI [{lo:+.3f}, {hi:+.3f}]  "
              f"p_boot {r['p_bootstrap']:.4f}  wilcoxon {r['wilcoxon_p']}  stems {r['stems_favouring_ref']}/{len(sids)}")

with open("results/bootstrap.csv", "w", newline="") as f:
    wri = csv.DictWriter(f, fieldnames=rows[0].keys()); wri.writeheader(); wri.writerows(rows)
