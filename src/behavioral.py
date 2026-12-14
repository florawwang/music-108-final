"""Score model predictions against listeners' sung continuations."""
from __future__ import annotations
import csv, math, re
from collections import defaultdict
from pathlib import Path
from scipy.stats import spearmanr


def to_rel(midi_notes, tonic_pc):
    rel = [m - tonic_pc for m in midi_notes]
    base = (min(rel) // 12) * 12
    return [r - base for r in rel], base


def load_cloze(path=Path("data/raw/cloze_stimuli.csv")):
    stims = defaultdict(lambda: {"responses": defaultdict(int)})
    with open(path) as f:
        for row in csv.DictReader(f):
            s = stims[row["stimulus_id"]]
            s["tonic_pc"] = int(row["tonic_pc"]); s["mode"] = row["mode"]; s["condition"] = row.get("condition", "")
            s["stem_midi"] = [int(x) for x in row["stem_midi"].split()]
            s["responses"][int(row["response_midi"])] += int(row["count"])
    return dict(stims)


class PublishedLogProbs:
    """Baseline from the authors' published per-note log-probabilities (e.g. Temperley)."""

    def __init__(self, path, name):
        self.name, self.lp = name, defaultdict(dict)
        for line in Path(path).read_text().replace("\r", "\n").split("\n"):
            if line.strip():
                key, lp = line.split(","); code, midi = key.split("-")
                code = re.sub(r"([HL]C)0*(\d+)", r"\1\2", code)
                self.lp[code][int(midi)] = float(lp)

    def distribution_for_stimulus(self, sid, s):
        rel, base = to_rel(s["stem_midi"], s["tonic_pc"])
        ps = {m: math.exp(lp) for m, lp in self.lp[sid].items()}
        z = sum(ps.values())
        return {m - s["tonic_pc"] - base: p / z for m, p in ps.items()}


def evaluate(model, stims: dict):
    logp_sum = n = top1 = oov = 0
    model_p, human_p = [], []
    for sid, s in stims.items():
        rel_stem, base = to_rel(s["stem_midi"], s["tonic_pc"])
        if hasattr(model, "distribution_for_stimulus"):
            dist = model.distribution_for_stimulus(sid, s)
        else:
            dist = model.distribution(rel_stem)
        total = sum(s["responses"].values())
        for midi, c in s["responses"].items():
            r = midi - s["tonic_pc"] - base
            p = dist.get(r, 1e-6); oov += c * (r not in dist)
            logp_sum += c * math.log2(p); n += c
        modal = max(s["responses"], key=s["responses"].get) - s["tonic_pc"] - base
        top1 += max(dist, key=dist.get) == modal
        for r, p in dist.items():
            model_p.append(p); human_p.append(s["responses"].get(r + s["tonic_pc"] + base, 0) / total)
    rho = spearmanr(model_p, human_p).correlation
    return {"mean_logp": round(logp_sum / n, 3), "top1_match": round(top1 / len(stims), 3),
            "spearman": round(rho, 3), "n_stimuli": len(stims), "oov_frac": round(oov / n, 3)}


def per_stem_logp(model, stims: dict) -> dict:
    """Per-stimulus (sum of log2 P over sung notes, number of sung notes), for bootstraps."""
    out = {}
    for sid, s in stims.items():
        rel_stem, base = to_rel(s["stem_midi"], s["tonic_pc"])
        dist = (model.distribution_for_stimulus(sid, s) if hasattr(model, "distribution_for_stimulus")
                else model.distribution(rel_stem))
        tot = sum(c * math.log2(dist.get(midi - s["tonic_pc"] - base, 1e-6)) for midi, c in s["responses"].items())
        out[sid] = (tot, sum(s["responses"].values()))
    return out
