"""Same models on pitch, interval and interval+degree alphabets, on the corpus and on listeners."""
import csv, random, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.ngram import NGramModel
from src.zoo import neural_reg
from src.viewpoints import ViewpointModel
from src.stm import Mixture
from src.idyom import IdyomBaseline
from src.behavioral import load_cloze, evaluate, per_stem_logp

VIEWS = ["pitch", "interval", "interval+degree"]
random.seed(0)
mels = load(); random.shuffle(mels)
n_test = len(mels) // 10
test, train = [m["rel"] for m in mels[:n_test]], [m["rel"] for m in mels[n_test:]]
allseqs = [m["rel"] for m in mels]

def specs():
    for k in range(1, 6):
        for v in VIEWS:
            yield f"ngram-kn-{k} [{v}]", lambda k=k: NGramModel(k, "kn"), v
    for w in [1, 2, 4, 8]:
        for v in VIEWS:
            yield f"neural-reg-w{w} [{v}]", lambda w=w: neural_reg(w), v

# ---- corpus
rows = []
for name, make, v in specs():
    t = time.time(); m = ViewpointModel(make, v).fit(train); r = m.evaluate(test)
    rows.append({"model": name, "viewpoint": v, **r}); print(f"corpus {name:34s} {r['bits_per_note']:.3f} bits  top1 {r['top1_acc']:.3f} ({time.time()-t:.0f}s)")
with open("results/viewpoints_heldout.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

# ---- listeners
models = {}
for name, make, v in specs():
    if name.startswith("ngram-kn-1 ") or name.startswith("ngram-kn-2 ") or name.startswith("ngram-kn-3 ") or name.startswith("neural-reg-w4 ") or name.startswith("neural-reg-w1 "):
        models[name] = ViewpointModel(make, v).fit(allseqs)
for k in ("ngram-kn-1", "neural-reg-w4"):
    models[f"{k} [pitch ⊕ interval] (unlinked mix)"] = Mixture([models[f"{k} [pitch]"], models[f"{k} [interval]"]], bias=1.0)
models["idyom hp unlinked (authors)"] = IdyomBaseline("idyom hp unlinked")
models["idyom essen linked (authors)"] = IdyomBaseline("idyom essen linked")

rng = np.random.default_rng(0); B = 10_000
rows, boots = [], []
REF = "ngram-kn-1 [pitch]"; IDY = "idyom hp unlinked (authors)"
for exp in ["exp1", "exp2"]:
    stims = load_cloze(Path(f"data/processed/cloze_{exp}.csv")); sids = sorted(stims)
    per = {n: per_stem_logp(m, stims) for n, m in models.items()}
    S = {n: np.array([per[n][s][0] for s in sids]) for n in models}; N = np.array([per[REF][s][1] for s in sids])
    idx = rng.integers(0, len(sids), size=(B, len(sids)))
    def gap(a, b):
        d = (S[a][idx].sum(1) - S[b][idx].sum(1)) / N[idx].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5]); obs = (S[a].sum() - S[b].sum()) / N.sum()
        p = 2 * min((d <= 0).mean(), (d >= 0).mean()); return obs, lo, hi, max(p, 1 / B), wilcoxon(S[a] / N, S[b] / N).pvalue, int(((S[a] - S[b]) > 0).sum())
    for n, m in models.items():
        r = evaluate(m, stims); rows.append({"experiment": exp, "model": n, **r})
        print(f"{exp} {n:44s} logp {r['mean_logp']:7.3f}  top1 {r['top1_match']:.2f}")
    print()
    for n in models:
        if n in (REF, IDY): continue
        for label, a, b in [(f"{n} minus {REF}", n, REF), (f"{IDY} minus {n}", IDY, n)]:
            obs, lo, hi, p, w, k = gap(a, b)
            boots.append({"experiment": exp, "comparison": label, "diff_bits": round(obs, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                          "p_bootstrap": round(p, 4), "wilcoxon_p": f"{w:.2e}", "stems_favouring_first": k})
            print(f"{exp} {label:82s} {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f} stems {k}/90")
    print()
with open("results/viewpoints_behavioral.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
with open("results/viewpoints_bootstrap.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=boots[0].keys()); w.writeheader(); w.writerows(boots)
