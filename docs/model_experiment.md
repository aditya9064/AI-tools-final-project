# NeuroDrive model experiment 01

Model implementation and training were authorized on November 27, 2026. The
previous pause is lifted for this research milestone. Individual team ownership
and final submission remain to be reviewed by the team.

## Research question and scope

Can a Random Forest, a CNN, and a CNN-LSTM predict an expert's normalized steering
command on held-out procedural routes? Does horizontal-reflection augmentation
improve the same CNN? The output is a dimensionless MetaDrive steering command in
[-1, 1], not a physical steering angle in degrees.

This implementation uses locally recorded MetaDrive demonstrations. The older
proposal names Udacity CH2 and offline-only prediction; reconcile that scope with
the professor before submission. No Udacity data has been downloaded or used in
this experiment. The professor's original assignment is not present in this
checkout, so the submission checklist currently relies on the project notes.

## Fixed protocol

The protocol is declared in `config/model_experiment.json` before fitting.

- Collect the twelve new straight/curve scenarios listed in
  `scripts/collect_research.py`, retaining every outcome.
- Independently validate episodes. Prefer the longest arrived recording per route;
  omit overlapping recordings of the same route from this corpus.
- Shuffle route identities with seed 1729. Reserve ceil(20%) of routes each for
  validation and test; train on the remaining routes.
- Protect test, then validation, then training when removing cross-partition exact
  PNG or postprocessed-image hash matches. The frozen manifest records exclusions.
- Crop away the top 30 pixels, resize to 96x48 RGB and normalize to [-0.5, 0.5].
  Supply speed/30 and one-hot navigation. Exclude world position, expert internals,
  future actions and future outcomes from inputs.
- Build consecutive five-frame windows within episodes. Missing/excluded frames
  break a window. All methods use the same training and evaluation endpoints.
- Train a 160-tree Random Forest on spatial RGB means and image gradients, a small
  CNN, the identical CNN with horizontal reflection, and a CNN-LSTM. Include zero
  steering and training-mean references.
- CNN-LSTM receives five images over a 0.4-second span; the other approaches receive
  the current image. Disclose this information difference.
- Neural optimization: CPU, seed 42, AdamW, learning rate 0.001, weight decay
  0.0001, batch size 64, maximum 30 epochs, seven-epoch early-stopping patience.
  Targets are scaled by five during optimization and converted back for reporting.
- Choose each checkpoint and the deployment candidate by validation route-macro
  MAE. Score the test comparison only after all fitting/selection. Do not retune
  based on test results, including simulator outcomes.
- Report MAE, RMSE, 95th-percentile absolute error, turning MAE, straight MAE,
  turning-direction accuracy and route-macro MAE. Route-macro MAE gives every
  route equal weight. Turns use the descriptive |steering| >= 0.05 threshold.

## Closed-loop gate

Evaluate the validation-selected model and zero-steering reference on every held-out
test route. Use the shared speed-only controller
`clip(0.15 * (20 - speed_kmh), -1, 1)`. No IDM action, lidar-derived steering,
emergency-brake override or corrective takeover is used. LSTM startup history
repeats the first image until five observations exist.

Arrival succeeds. Collision, off-road, unexpected termination or a 1,200-decision
timeout fails. Preserve native route progress rather than rewriting it to 100%.
Each route/model pair runs once; this is a bounded check, not a multi-trial safety
benchmark. Logs and camera frames are retained for failed runs too.

## Reproduction

From the repository root:

```sh
/opt/homebrew/bin/python3.10 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements-ml-lock.txt -e .
.venv-ml/bin/python -m pytest
.venv-ml/bin/python -m neurodrive.models.dataset \
  --raw data/raw --output data/processed/reproduction.json --seed 1729
.venv-ml/bin/python -m neurodrive.models.train \
  --dataset data/processed/research-v1.json \
  --output results/model-reproduction --epochs 30 --seed 42
```

Use a new output directory for each frozen dataset, training run and evaluation.
The frozen manifest checks source and image hashes before fitting. The training
protocol records exact dependencies, seed, device and source-code hashes. Full
environment reproduction includes Mac-specific simulator dependencies; other
platforms require separate verification. Seed control does not guarantee identical
floating-point results across platforms or library versions.

Existing completed results are explored in
`notebooks/NeuroDrive_Model_Comparison.ipynb` and
`results/model-v1/report/index.html`. The notebook displays saved results and
contains an explicit optional retraining cell; its analysis execution does not
silently refit models.

## Limitations and next experiments

The corpus has one simulator, fixed weather, no traffic-trained model and only
straight/curve blocks. All navigation labels currently say forward. Distinct
procedural route identities can share road geometry; exact-hash exclusions do not
establish complete semantic independence. Single-seed neural results and a small
number of test routes cannot support significance or robust generalization claims.
Expert-image prediction can succeed while feedback driving fails.

Future work should use repeated training seeds, more independent geometry,
recovery demonstrations and additional separately validated scenario tiers.
No camera-only obstacle detector, learned braking policy or real-vehicle safety
claim is part of this milestone.

## Implementation references

- [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch convolution](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [Random Forest regression](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
