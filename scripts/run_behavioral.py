"""Score every model against the sung continuations in both experiments."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.zoo import ngram_models, WINDOWS, neural_plain, neural_reg
from src.idyom import IdyomBaseline, FILES as IDYOM_FILES
from src.behavioral import load_cloze, evaluate, PublishedLogProbs

seqs = [m["rel"] for m in load()]
models = ngram_models(seqs)
for w in WINDOWS:
    models[f"neural-plain-w{w}"] = neural_plain(w).fit(seqs)
    models[f"neural-reg-w{w}"] = neural_reg(w).fit(seqs)
for name in IDYOM_FILES:
    models[f"{name} (authors)"] = IdyomBaseline(name)
models["temperley (authors)"] = PublishedLogProbs("data/raw/osf_wgz9t/code/Temperley_logProbabilities.csv", "temperley")
models["temperley+key (authors)"] = PublishedLogProbs("data/raw/osf_wgz9t/code/logProbabilities_with_keys.csv", "temperley-key")

rows = []
for exp in ["exp1", "exp2"]:
    stims = load_cloze(Path(f"data/processed/cloze_{exp}.csv"))
    for cond in ["all", "AC", "NC"]:
        sub = stims if cond == "all" else {k: v for k, v in stims.items() if v["condition"] == cond}
        for name, m in models.items():
            r = {"experiment": exp, "condition": cond, "model": name, **evaluate(m, sub)}
            rows.append(r)
            if cond == "all":
                print(f"{exp} {name:24s} logp {r['mean_logp']:7.3f}  top1 {r['top1_match']:.2f}  rho {r['spearman']:.3f}")
Path("results").mkdir(exist_ok=True)
with open("results/behavioral.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
