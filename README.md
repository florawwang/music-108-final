# music-108-final

Code for Music 108 Final Project. See the paper for methods and results.

## Run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run everything from this folder. The first line installs the dependencies, the second parses the Essen corpus that ships with music21 (the models need it, run it once), and each remaining script writes its table or figure to `results/`. The behavioral scripts take a few minutes each on a laptop because they train the neural networks.

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.essen                   # parse the Essen corpus (~40 s)
.venv/bin/python scripts/run_ngram.py           # Table 1, n-gram rows
.venv/bin/python scripts/run_neural.py          # Table 1, neural row
.venv/bin/python scripts/run_behavioral.py      # Table 2
.venv/bin/python scripts/run_bootstrap.py       # confidence intervals for Table 2
.venv/bin/python scripts/run_cadence.py         # Table 3
.venv/bin/python scripts/run_stm.py             # Results 4, short-term learning
.venv/bin/python scripts/run_viewpoints.py      # Results 4, note representation
.venv/bin/python scripts/make_figure.py         # Figure 1
.venv/bin/python scripts/make_cadence_figure.py # Figure 2
```

Behavioral data in `data/raw/osf_wgz9t/` are from [osf.io/wgz9t](https://osf.io/wgz9t/) (Morgan et al. 2019).