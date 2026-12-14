"""The set of models every evaluation script compares."""
from src.ngram import NGramModel
from src.neural import NeuralPredictor

ORDERS = range(0, 6)
WINDOWS = [1, 2, 3, 4, 5, 6, 8]


def ngram_models(seqs):
    out = {}
    for k in ORDERS:
        out[f"ngram-wb-{k}"] = NGramModel(k, "wb").fit(seqs)
        out[f"ngram-kn-{k}"] = NGramModel(k, "kn").fit(seqs)
    return out


def neural_plain(window, seed=0):
    return NeuralPredictor(window=window, epochs=4, seed=seed)


def neural_reg(window, seed=0):
    return NeuralPredictor(window=window, epochs=20, seed=seed, patience=3, dropout=0.3)
