# notebooks/

**This directory is intentionally empty of notebooks.**

Every result in this repository is produced by the `run.py` pipeline, not by a notebook. The
pipeline runs as ordered stages, each an entry point in `scripts/` backed by library code
in `src/`:

```
python run.py data         # download + clean HCRIS, match Sheps closure labels
python run.py features     # build the lagged hospital-year panel
python run.py train        # temporal CV, Optuna tuning, isotonic calibration
python run.py evaluate     # hold-out, calibration, fairness slices, decision curves
python run.py explain      # SHAP and PDP
python run.py dashboard    # render docs/index.html
python run.py sensitivity  # pre-COVID hold-out and K=1 experiments
```

This was a deliberate choice, recorded in [`DECISIONS.md`](../DECISIONS.md). A temporal
validation design is easy to break with out-of-order cell execution: run a training cell
after a feature cell that has already been re-run with different parameters and the
train/test boundary silently moves. Putting the pipeline in scripts under `run.py` makes
that boundary reproducible and lets it be asserted in tests
(`tests/test_holdout_boundary.py`, `tests/test_feature_lag.py`).

Exploratory notebooks may be added here later. If any are, no reported result will depend
on them, and none will be part of the reproduction path.
