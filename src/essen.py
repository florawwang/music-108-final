"""Load the Essen Folksong Collection (via music21) into tonic-relative pitch sequences."""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from music21 import corpus, key as m21key

EXCLUDE = {"test0.abc", "test1.abc", "testd.abc", "teste.abc"}


def _tune_to_record(score, fname: str, idx: int):
    ks = list(score.recurse().getElementsByClass(m21key.Key))
    if ks:
        k = ks[0]
    else:
        sig = list(score.recurse().getElementsByClass(m21key.KeySignature))
        k = sig[0].asKey() if sig else score.analyze("key")
    tonic_pc = k.tonic.pitchClass
    notes = [n for n in score.recurse().notes if n.isNote]
    if len(notes) < 4:
        return None
    midi = [n.pitch.midi for n in notes]
    rel = [m - tonic_pc for m in midi]
    base = (min(rel) // 12) * 12
    rel = [r - base for r in rel]
    return {
        "id": f"{Path(fname).stem}-{idx}",
        "source_file": fname,
        "title": (score.metadata.title or "") if score.metadata else "",
        "tonic": tonic_pc,
        "mode": k.mode,
        "midi": midi,
        "rel": rel,
        "dur": [float(n.quarterLength) for n in notes],
    }


def _parse_file(path: str):
    fname = Path(path).name
    opus = corpus.parse(f"essenFolksong/{fname}")
    scores = opus.scores if hasattr(opus, "scores") else [opus]
    out = []
    for i, s in enumerate(scores):
        try:
            rec = _tune_to_record(s, fname, i)
        except Exception as e:
            print(f"skip {fname}#{i}: {e}", file=sys.stderr)
            rec = None
        if rec:
            out.append(rec)
    print(f"{fname}: {len(out)} tunes", file=sys.stderr)
    return out


def build_cache(out_path: Path, workers: int = 6):
    paths = [str(p) for p in corpus.getComposer("essenFolksong") if Path(p).name not in EXCLUDE]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with ProcessPoolExecutor(workers) as ex, out_path.open("w") as f:
        for recs in ex.map(_parse_file, paths):
            for r in recs:
                f.write(json.dumps(r) + "\n")
                n += 1
    print(f"wrote {n} melodies to {out_path}", file=sys.stderr)


def load(path: Path = Path("data/processed/essen.jsonl")):
    with open(path) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    build_cache(Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/essen.jsonl"))
