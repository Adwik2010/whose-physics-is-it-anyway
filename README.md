# Whose Physics Is It Anyway?

[Read the paper](paper/main.pdf) · [Edit the LaTeX](paper/main.tex) · [Run the benchmark](bench/README.md) · [Inspect calibration results](bench/repeats/)

When two models can predict the same rebound, which calculation does a stitched model use? A receiver can use a donor encoder's history while ignoring the donor head's prediction. Swapping that prediction between two collisions can help distinguish the routes. An unintended change to the receiver can also mimic a donor contribution exactly.

**Status.** This is an AI-generated research draft for human review. The anonymous ICLR 2027 template has its standard review header. No conference submission or acceptance is claimed. This public repository identifies its owner. See the [AI use statement](paper/main.tex) for the scope of AI assistance. The draft requires human intellectual leadership, verification and writing before any submission.

## Main findings

- In 12 blocks of learned predictors with constructed routing, natural observations excluded zero donor weight in 20 of 60 nonzero cases. Clean swaps did so in 49, with 43 separations guaranteed under the stated limits.
- Across six new calibration splits, the intervals contained the planted weight in 270 of 270 in-range cases and 34 of 270 faster cases at the original .002 padding. Incompatible observations count as misses. The 270 cases share 18 decoders.
- An incorrectly specified edit can still fit the response model. Use the bounds only with evidence for the candidate paths, fixed mixture, leakage model and decoder tolerance.
- Removing the material-by-friction interaction still let two methods pass 19 of 20 original blocks each. The benchmark separately checks the interaction, including the transition to sticking.
- On nine measured balls the uncalibrated bridge lost to a fixed coefficient. These data test the value of history only.

## Reproduce locally

Use Python 3.12 and a fresh environment. The simulation needs only NumPy. Matplotlib is optional for redrawing figures. The source project already contains the figures and table bodies.

```console
python -m pip install numpy==2.2.6
python -B tables.py --check
cd bench
python -B reproduce.py ../quick --quick
python -B check_repeats.py repeats
```

For a full rerun, continue in `bench`. Each generator requires a new output directory. The first command retrains the original benchmark and the next two regenerate and check the six new splits. See the [benchmark guide](bench/README.md) for protocols, uncertainty and numeric tolerances.

```console
python -B reproduce.py ../full --jobs 3
python -B repeat.py ../fresh --jobs 2
python -B check_repeats.py ../fresh
```

## Build the paper

From the repository root, the following commands redraw three vector figures, generate eight table bodies and compile the manuscript. To use the supplied artwork and tables, skip directly to `cd paper`. The [standalone build guide](paper/README.md) lists the TeX dependencies and template source.

```console
python -m pip install matplotlib==3.10.8
python -B figures.py
python -B tables.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Sources

The adapted [measured data](bench/sliotar.csv) are from Ian Kiernan's [GAA Smart Sliotar dataset](https://doi.org/10.5281/zenodo.17192316), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include selected columns, date and unit formatting, and calculated rebound speeds. See the [data audit](bench/source.md) and [bibliography](paper/references.bib). Third-party TeX files retain their original notices.