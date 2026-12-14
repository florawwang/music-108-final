"""Fixed-window neural predictor: embeds the previous N notes and predicts the next."""
from __future__ import annotations
import math, random
from typing import Sequence
import torch, torch.nn as nn, torch.nn.functional as F


class WindowMLP(nn.Module):
    def __init__(self, vocab_size: int, window: int, emb: int = 16, hidden: int = 128, dropout: float = 0.0):
        super().__init__()
        self.window = window
        self.pad = vocab_size
        self.emb = nn.Embedding(vocab_size + 1, emb)
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(window * emb, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, vocab_size))

    def forward(self, ctx):
        return self.net(self.emb(ctx).flatten(1))


class NeuralPredictor:
    """Wraps WindowMLP with the same fit / distribution / evaluate API as NGramModel."""

    def __init__(self, window: int, epochs: int = 5, seed: int = 0, patience: int | None = None,
                 val_frac: float = 0.05, **kw):
        """patience=None trains for `epochs` epochs; otherwise early-stops on a validation split."""
        self.window, self.epochs, self.kw, self.seed = window, epochs, kw, seed
        self.patience, self.val_frac = patience, val_frac

    def _encode(self, melodies):
        X, y = [], []
        for mel in melodies:
            ids = [self.idx[v] for v in mel]
            padded = [self.model.pad] * self.window + ids
            for i in range(self.window, len(padded)):
                X.append(padded[i - self.window:i]); y.append(padded[i])
        return torch.tensor(X), torch.tensor(y)

    def fit(self, melodies: Sequence[Sequence[int]]):
        torch.manual_seed(self.seed); random.seed(self.seed)
        self.vocab = sorted({v for m in melodies for v in m})
        self.idx = {v: i for i, v in enumerate(self.vocab)}
        self.model = WindowMLP(len(self.vocab), self.window, **self.kw)
        melodies = list(melodies)
        if self.patience is not None:
            random.shuffle(melodies)
            n_val = max(1, int(len(melodies) * self.val_frac))
            val, melodies = melodies[:n_val], melodies[n_val:]
            Xv, yv = self._encode(val)
        X, y = self._encode(melodies)
        opt = torch.optim.Adam(self.model.parameters(), lr=2e-3)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(X))
            for b in range(0, len(X), 512):
                i = perm[b:b + 512]
                loss = F.cross_entropy(self.model(X[i]), y[i])
                opt.zero_grad(); loss.backward(); opt.step()
            if self.patience is not None:
                self.model.eval()
                with torch.no_grad():
                    vl = F.cross_entropy(self.model(Xv), yv).item()
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    @torch.no_grad()
    def distribution(self, context: Sequence[int]) -> dict:
        ids = [self.idx.get(v, self.model.pad) for v in context]
        ctx = ([self.model.pad] * self.window + ids)[-self.window:]
        p = F.softmax(self.model(torch.tensor([ctx])), -1)[0]
        return {v: float(p[i]) for i, v in enumerate(self.vocab)}

    @torch.no_grad()
    def evaluate(self, melodies, min_pos: int = 0):
        X, y = self._encode(melodies)
        keep = torch.tensor([i >= min_pos for m in melodies for i in range(len(m))])
        X, y = X[keep], y[keep]
        logp = F.log_softmax(self.model(X), -1)
        nll = -logp[torch.arange(len(y)), y].mean().item() / math.log(2)
        acc = (logp.argmax(-1) == y).float().mean().item()
        return {"bits_per_note": nll, "top1_acc": acc, "n_events": len(y)}
