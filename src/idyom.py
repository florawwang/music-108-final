"""The authors' IDyOM predictions (Pearce 2005), read from the OSF .dat files, as a baseline."""
from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
from src.behavioral import to_rel

RAW = Path("data/raw/osf_wgz9t")
FILES = {
    "idyom essen linked": "idyom/essen_linked.dat",
    "idyom essen unlinked": "idyom/essen_unlinked.dat",
    "idyom hp linked": "idyom/hp_linked.dat",
    "idyom hp unlinked": "idyom/hp_unlinked.dat",
}


def stem_lengths():
    names, lens = (RAW / "code/melody_stem_lengths.txt").read_text().replace("\r", "\n").split("\n")[:2]
    return dict(zip(names.split(), map(int, lens.split())))


class IdyomBaseline:
    def __init__(self, name: str):
        self.name = name
        lens = stem_lengths()
        self.dist, self.stem_pitches = {}, defaultdict(list)
        lines = (RAW / FILES[name]).read_text().replace("\r", "\n").strip().split("\n")
        header = lines[0].split()
        pitch_cols = [(i, int(h.split(".")[1])) for i, h in enumerate(header) if re.fullmatch(r"cpitch\.\d+", h)]
        iname, inote, icp = header.index("melody.name"), header.index("note.id"), header.index("cpitch")
        for line in lines[1:]:
            f = line.split()
            mel = f[iname].strip('"'); note = int(f[inote])
            self.stem_pitches[mel].append(int(f[icp]))
            if mel in lens and note == lens[mel] + 1:
                self.dist[mel] = {midi: float(f[i]) for i, midi in pitch_cols}

    @staticmethod
    def _old_name(sid: str) -> str:
        """'HC5' -> 'AC05', 'LC12' -> 'NC12'."""
        cond, n = re.fullmatch(r"([HL])C(\d+)", sid).groups()
        return f"{'A' if cond == 'H' else 'N'}C{int(n):02d}"

    def distribution_for_stimulus(self, sid, s):
        rel, base = to_rel(s["stem_midi"], s["tonic_pc"])
        d = self.dist[self._old_name(sid)]
        z = sum(d.values())
        return {m - s["tonic_pc"] - base: p / z for m, p in d.items()}
