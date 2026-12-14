"""Convert the OSF melodic-cloze data (osf.io/wgz9t) into data/processed/cloze_exp{1,2}.csv."""
from __future__ import annotations
import csv, io, re
from collections import Counter, defaultdict
from pathlib import Path
from music21 import converter

RAW = Path("data/raw/osf_wgz9t")
PC = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def read_mac_csv(path):
    text = path.read_text().replace("\r\n", "\n").replace("\r", "\n")
    return list(csv.DictReader(io.StringIO(text)))


def note_to_midi(name: str) -> int:
    m = re.fullmatch(r"([A-G]#?)(\d)", name)
    return PC[m.group(1)] + 12 * (int(m.group(2)) + 1)


def item_map():
    """Map old item codes ('HC2') to MIDI stem names ('AC01')."""
    out = {}
    for line in (RAW / "code/new_melody_numbers.csv").read_text().replace("\r", "\n").split("\n"):
        if line.strip():
            old_cond, old_n, new_cond, new_n, *_ = line.split(",")
            out[f"{old_cond}{int(old_n)}"] = f"{new_cond}{int(new_n):02d}"
    return out


def stems():
    out = {}
    for p in sorted((RAW / "midi").glob("*.mid")):
        out[p.stem] = [n.pitch.midi for n in converter.parse(p).stripTies().recurse().notes]
    return out


def keys_from_exp2():
    """Tonic pitch class per item code."""
    k = {}
    for r in read_mac_csv(RAW / "exp2/exp2_data.csv"):
        code = re.match(r"([HL]C\d+)", r["item"]).group(1)
        k[code] = PC[r["musKey"]]
    return k


def responses_exp1():
    resp = defaultdict(Counter)
    for fn in ["HC_data.csv", "LC_data.csv"]:
        for r in read_mac_csv(RAW / "exp1" / fn):
            if not r["noteOctave"]:
                continue
            midi = note_to_midi(r["noteOctave"]) + (12 if "m" in r["file"].replace(".wav", "")[-1] else 0)
            resp[r["code"]][midi] += 1
    return resp


def responses_exp2():
    resp = defaultdict(Counter)
    for r in read_mac_csv(RAW / "exp2/exp2_data.csv"):
        midi = int(float(r["MIDI"]))
        if midi == 0:
            continue
        code = re.match(r"([HL]C\d+)", r["item"]).group(1)
        resp[code][midi + (12 if r["sex"] == "M" else 0)] += 1
    return resp


def write(exp: str, out: Path):
    imap, st, keys = item_map(), stems(), keys_from_exp2()
    resp = responses_exp1() if exp == "exp1" else responses_exp2()
    rows, skipped = [], []
    for code, counter in sorted(resp.items()):
        if code not in imap:
            skipped.append(code); continue
        stem = st[imap[code]]
        cond = "AC" if code.startswith("HC") else "NC"
        for midi, c in sorted(counter.items()):
            rows.append({"stimulus_id": code, "condition": cond, "tonic_pc": keys[code], "mode": "major",
                         "stem_midi": " ".join(map(str, stem)), "response_midi": midi, "count": c})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    n_items = len({r["stimulus_id"] for r in rows}); n_resp = sum(r["count"] for r in rows)
    print(f"{exp}: {n_items} stimuli, {n_resp} responses -> {out}  (skipped items without MIDI: {skipped})")


if __name__ == "__main__":
    write("exp1", Path("data/processed/cloze_exp1.csv"))
    write("exp2", Path("data/processed/cloze_exp2.csv"))
