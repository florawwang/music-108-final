"""Alternative alphabets (pitch, interval, interval+degree) for the same models."""
from __future__ import annotations
import math
from typing import Callable, Sequence


def _symbols(seq: Sequence[int], viewpoint: str):
    if viewpoint == "pitch":
        return list(seq)
    ints = [b - a for a, b in zip(seq, seq[1:])]
    if viewpoint == "interval":
        return ints
    if viewpoint == "interval+degree":
        return [(i, p % 12) for i, p in zip(ints, seq[1:])]
    raise ValueError(viewpoint)


class ViewpointModel:
    def __init__(self, make_base: Callable[[], object], viewpoint: str, name: str = ""):
        self.make_base, self.viewpoint, self.name = make_base, viewpoint, name

    def fit(self, melodies: Sequence[Sequence[int]]):
        self.vocab = sorted({v for m in melodies for v in m})
        sym_seqs = [_symbols(m, self.viewpoint) for m in melodies]
        self.ids = {}
        for s in sym_seqs:
            for x in s:
                self.ids.setdefault(x, len(self.ids))
        self.base = self.make_base().fit([[self.ids[x] for x in s] for s in sym_seqs])
        return self

    def distribution(self, context: Sequence[int]) -> dict:
        V = len(self.vocab)
        if self.viewpoint != "pitch" and len(context) == 0:
            return {v: 1 / V for v in self.vocab}
        ctx_ids = [self.ids.get(x, 0) for x in _symbols(context, self.viewpoint)]
        base_d = self.base.distribution(ctx_ids)
        d = {}
        for v in self.vocab:
            sym = _symbols(list(context) + [v], self.viewpoint)[-1]
            d[v] = base_d.get(self.ids.get(sym, -1), 0.0)
        z = sum(d.values())
        eps = 1e-3
        return {v: (1 - eps) * p / z + eps / V for v, p in d.items()} if z > 0 else {v: 1 / V for v in self.vocab}

    def evaluate(self, melodies, min_pos: int = 1):
        nll = 0.0; correct = 0; n = 0
        for mel in melodies:
            for i in range(max(min_pos, 1), len(mel)):
                d = self.distribution(mel[:i])
                nll -= math.log2(d.get(mel[i], 1e-3 / len(self.vocab)))
                correct += max(d, key=d.get) == mel[i]; n += 1
        return {"bits_per_note": nll / n, "top1_acc": correct / n, "n_events": n}
