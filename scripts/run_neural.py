"""Train fixed-window neural models for windows 1..8 and evaluate on held-out melodies."""
import csv, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.essen import load
from src.zoo import WINDOWS, neural_plain, neural_reg

random.seed(0)
mels = load(); random.shuffle(mels)
n_test = len(mels) // 10
test, train = mels[:n_test], mels[n_test:]
train_seqs = [m["rel"] for m in train]; test_seqs = [m["rel"] for m in test]

rows = []
for variant, make in [("plain", neural_plain), ("reg", neural_reg)]:
    for w in WINDOWS:
        t = time.time()
        m = make(w).fit(train_seqs)
        r = m.evaluate(test_seqs); r7 = m.evaluate(test_seqs, min_pos=6)
        rows.append({"model": f"neural-{variant}-w{w}", "variant": variant, "window": w, **r,
                     "bits_per_note_pos7plus": r7["bits_per_note"], "top1_acc_pos7plus": r7["top1_acc"]})
        print(f"neural-{variant}-w{w}: {r['bits_per_note']:.3f} bits/note, top1 {r['top1_acc']:.3f} | from note 7: {r7['bits_per_note']:.3f} ({time.time()-t:.0f}s)")
with open("results/neural_heldout.csv", "w", newline="") as f:
    wri = csv.DictWriter(f, fieldnames=rows[0].keys()); wri.writeheader(); wri.writerows(rows)
