"""Short-term model fitted to the current melody, and IDyOM-style entropy-weighted mixing."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from typing import Sequence


def _entropy(d: dict) -> float:
    return -sum(p * math.log2(p) for p in d.values() if p > 0)


class ShortTermModel:
    def __init__(self, order: int = 2, repr: str = "interval", vocab=None):
        assert repr in ("pitch", "interval")
        self.order, self.repr, self.vocab = order, repr, sorted(vocab)

    def distribution(self, context: Sequence[int]) -> dict:
        V = len(self.vocab)
        if len(context) < 2:
            return {v: 1 / V for v in self.vocab}
        seq = list(context) if self.repr == "pitch" else [b - a for a, b in zip(context, context[1:])]
        counts = [defaultdict(Counter) for _ in range(self.order + 1)]
        for i in range(len(seq)):
            for k in range(self.order + 1):
                if i - k >= 0:
                    counts[k][tuple(seq[i - k:i])][seq[i]] += 1
        syms = set(seq)
        if self.repr == "interval":
            syms |= {-12, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 12}
        floor = {s: 1 / len(syms) for s in syms}

        def prob(sym, k):
            if k < 0:
                return floor.get(sym, 0.0)
            lower = prob(sym, k - 1)
            c = counts[k].get(tuple(seq[len(seq) - k:]) if k else ())
            if not c:
                return lower
            total, types = sum(c.values()), len(c)
            lam = total / (total + types)
            return lam * c[sym] / total + (1 - lam) * lower

        p_sym = {s: prob(s, self.order) for s in syms}
        if self.repr == "pitch":
            d = {v: p_sym.get(v, 0.0) for v in self.vocab}
        else:
            last = context[-1]
            d = {v: p_sym.get(v - last, 0.0) for v in self.vocab}
        z = sum(d.values())
        if z <= 0:
            return {v: 1 / V for v in self.vocab}
        eps = 0.01
        return {v: (1 - eps) * p / z + eps / V for v, p in d.items()}


class Mixture:
    """Entropy-weighted mean of several models' distributions."""

    def __init__(self, models: Sequence, bias: float = 1.0, name: str = ""):
        self.models, self.bias, self.name = list(models), bias, name

    def distribution(self, context: Sequence[int]) -> dict:
        dists = [m.distribution(context) for m in self.models]
        keys = sorted(set().union(*[d.keys() for d in dists]))
        ws = [_entropy(d) ** (-self.bias) for d in dists]
        z = sum(ws)
        out = {k: sum(w * d.get(k, 0.0) for w, d in zip(ws, dists)) / z for k in keys}
        s = sum(out.values())
        return {k: v / s for k, v in out.items()}
