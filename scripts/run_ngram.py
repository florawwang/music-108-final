"""Train n-gram models of order 0..5 on Essen and evaluate on held-out melodies."""
import csv, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.zoo import ngram_models

random.seed(0)
mels = load(); random.shuffle(mels)
n_test = len(mels) // 10
test, train = mels[:n_test], mels[n_test:]
train_seqs = [m["rel"] for m in train]; test_seqs = [m["rel"] for m in test]
print(f"train {len(train)} test {len(test)} vocab {len({x for s in train_seqs for x in s})}")

rows = []
for name, m in ngram_models(train_seqs).items():
    t = time.time()
    r_all = m.evaluate(test_seqs); r_late = m.evaluate(test_seqs, min_pos=6)
    rows.append({"model": name, "order": m.order, "smoothing": m.smoothing, **r_all,
                 "bits_per_note_pos7plus": r_late["bits_per_note"], "top1_acc_pos7plus": r_late["top1_acc"]})
    print(f"{name:12s}: {r_all['bits_per_note']:.3f} bits/note, top1 {r_all['top1_acc']:.3f} | from note 7: {r_late['bits_per_note']:.3f} ({time.time()-t:.0f}s)")
Path("results").mkdir(exist_ok=True)
with open("results/ngram_heldout.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
