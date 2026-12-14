"""N-gram models of melodic pitch with Witten-Bell or Kneser-Ney smoothing."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from typing import Sequence

START = "<s>"


class NGramModel:
    def __init__(self, order: int, smoothing: str = "kn"):
        assert order >= 0 and smoothing in ("wb", "kn")
        self.order, self.smoothing = order, smoothing
        self.counts = [defaultdict(Counter) for _ in range(order + 1)]
        self.vocab: set = set()

    def fit(self, melodies: Sequence[Sequence[int]]):
        for mel in melodies:
            self.vocab.update(mel)
            padded = [START] * self.order + list(mel)
            for i in range(self.order, len(padded)):
                nxt = padded[i]
                for k in range(self.order + 1):
                    self.counts[k][tuple(padded[i - k:i])][nxt] += 1
        self._V = len(self.vocab)
        if self.smoothing == "kn":
            self._build_kn()
        return self

    def _build_kn(self):
        self.cont = [defaultdict(Counter) for _ in range(self.order)]
        for k in range(self.order):
            for ctx, c in self.counts[k + 1].items():
                for w in c:
                    self.cont[k][ctx[1:]][w] += 1
        self.D = []
        for k in range(self.order + 1):
            table = self.counts[k] if k == self.order else self.cont[k]
            n1 = sum(1 for c in table.values() for v in c.values() if v == 1)
            n2 = sum(1 for c in table.values() for v in c.values() if v == 2)
            self.D.append(min(0.99, max(0.1, n1 / (n1 + 2 * n2))) if (n1 + n2) else 0.75)

    def _prob_wb(self, nxt, ctx: tuple, k: int) -> float:
        if k < 0:
            return 1.0 / self._V
        lower = self._prob_wb(nxt, ctx, k - 1)
        c = self.counts[k].get(ctx[len(ctx) - k:] if k else ())
        if not c:
            return lower
        total, types = sum(c.values()), len(c)
        lam = total / (total + types)
        return lam * c[nxt] / total + (1 - lam) * lower

    def _prob_kn(self, nxt, ctx: tuple, k: int) -> float:
        if k < 0:
            return 1.0 / self._V
        lower = self._prob_kn(nxt, ctx, k - 1)
        table = self.counts[k] if k == self.order else self.cont[k]
        c = table.get(ctx[len(ctx) - k:] if k else ())
        if not c:
            return lower
        total, types, D = sum(c.values()), len(c), self.D[k]
        return max(c[nxt] - D, 0) / total + D * types / total * lower

    def _ctx(self, context):
        return tuple(([START] * self.order + list(context))[-self.order:]) if self.order else ()

    def prob(self, nxt, context: Sequence[int]) -> float:
        f = self._prob_kn if self.smoothing == "kn" else self._prob_wb
        return f(nxt, self._ctx(context), self.order)

    def distribution(self, context: Sequence[int]) -> dict:
        f = self._prob_kn if self.smoothing == "kn" else self._prob_wb
        ctx = self._ctx(context)
        return {v: f(v, ctx, self.order) for v in sorted(self.vocab)}

    def evaluate(self, melodies: Sequence[Sequence[int]], min_pos: int = 0):
        """Mean cross-entropy (bits per note) and top-1 accuracy, scoring notes at index >= min_pos."""
        nll = 0.0; correct = 0; n = 0
        for mel in melodies:
            for i in range(min_pos, len(mel)):
                d = self.distribution(mel[:i])
                p = d.get(mel[i], 1.0 / self._V)
                nll -= math.log2(p)
                correct += max(d, key=d.get) == mel[i]
                n += 1
        return {"bits_per_note": nll / n, "top1_acc": correct / n, "n_events": n}
