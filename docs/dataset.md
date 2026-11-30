# Expert dataset collection and validation

## Status and scope

The Mac can collect genuine MetaDrive rule-based expert demonstrations. No model
has been implemented or trained. These small recordings validate the pipeline;
they are not the final training/validation/test dataset.

The collector currently supports empty procedural roads with straight (`S`) and
curve (`C`) blocks. Intersections, static obstacles and traffic are not yet tested.
An expert completing a route is not evidence that a learned model can drive it.

## Reproduce collection

From the repository root:

```sh
/opt/homebrew/bin/python3.10 -m venv .venv-metadrive
.venv-metadrive/bin/python -m pip install -r requirements-metadrive.txt -e ".[data]"
.venv-metadrive/bin/python -m pip check
.venv-metadrive/bin/python -m neurodrive.data.collector \
  --output data/raw/my-turn-episode --map SC --seed 0 --frames 800 --target-speed 20
.venv/bin/python -m neurodrive.data.validation data/raw/my-turn-episode \
  --report results/my-turn-validation.json
```

The final validation command requires the development environment installed with
`python -m pip install -e ".[dev,data]"`; it does not require MetaDrive. Validation
can also run with `.venv-metadrive/bin/python`.

The maximum frame argument is a recording limit, not a promised route length.
Collection stops on arrival, collision, off-road termination, or timeout.
Use a new episode directory and report filename for every run; neither is overwritten.
The source revision is verified before opening a simulator.

## Expert and label timing

The expert is MetaDrive's `IDMPolicy`, using its road-following steering controller
and longitudinal policy. Its target speed is 20 km/h in the recorded examples.
Lane changes are disabled for this initial road-following milestone.

The environment uses `EnvInputPolicy`: it applies the action explicitly supplied
by the collector. The collector calls the expert exactly once per decision, clips
both action components to [-1, 1], and verifies the resulting action against the
vehicle's reported steering and acceleration/braking values.

For each recorded decision:

1. Flush camera rendering without advancing physics and capture the current image.
2. Read the current decision index, speed, position, heading and navigation command.
3. Select the expert action for this state.
4. Advance exactly one environment decision step with that action.
5. Verify the selected/applied actions and record the next-step outcome.

Rendering is single-threaded. Camera capture checks that neither the vehicle
position nor decision index changed during rendering. All samples must have
consecutive observation/next-step indices.

Each decision advances five 0.02-second physics steps: 0.1 seconds of simulated
time, or 10 Hz. `sim_time_s` is relative decision time, not wall-clock time or an
independently timestamped physical camera measurement. Five expert warmup steps
are omitted before recording starts.

## Color and visual input

The CPU camera buffer is **BGR**, despite the API's RGB naming. The shared
`metadrive_camera_to_rgb` helper converts it to contiguous HWC RGB. Saved PNGs are
160x90, three-channel uint8 images. Pixel normalization for model input is not yet
implemented; future training/inference must share the same preprocessing.

Navigation marks, destination lines, navigation arrows and the interface are
disabled. Corrected images were visually inspected. A yellow center road marking
remains part of the road, as intended.

Earlier `expert-curve-*` recordings lack the verified RGB declaration and are
rejected by the current validator. Keep them diagnostic-only; do not include them
in EDA or training. An early configuration failure is also retained as failed.

## Episode files

```text
episode-directory/
  episode.json       # Schema, source/configuration, route identity and outcome
  samples.jsonl      # One observation/action transition per line
  images/*.png       # Numbered observation images
  quality.json       # Validation and descriptive statistics
```

The manifest includes route block parameters, spawn lane and checkpoints. A SHA-256
digest of that route description is the route identifier; different filenames or
random seeds alone do not establish different routes.

Each sample includes:

| Field | Purpose |
|---|---|
| Image path and SHA-256 | Observation and file-integrity check |
| Episode/route identifiers | Grouping and leakage prevention |
| Observation/next-step index and relative time | Temporal continuity |
| Speed and navigation command | Planned model auxiliary inputs |
| Selected steering and longitudinal action | Expert labels |
| Raw expert and applied actions | Clipping and alignment audit |
| Position and heading | Diagnostic state, not planned model input |
| Next-step arrival, crash, off-road and timeout flags | Honest episode outcomes |
| Next-step route progress | Simulator-reported progress |

Future model inputs are image, speed and navigation instruction. Do not feed
audit fields, expert internal state or next-step outcomes into a learned model.

## Validation

Checks include:

- Complete expert-recording status, declared RGB conversion and overlay settings.
- Matching episode/route identifiers, consecutive steps and relative timestamps.
- Finite numbers, valid action ranges, clipping consistency and applied-action agreement.
- Exact numbered image paths, matching image counts, file checksums and dimensions.
- Decodable, spatially nonconstant RGB images that change during the episode.
- No samples after termination and agreement between the final transition and outcome.

Malformed recordings fail explicitly. Interrupted/runtime-failed captures are
marked failed and do not receive a successful quality report. A structurally valid
expert crash/off-road episode is retained and flagged; the collector returns a
nonzero exit status. Failure to reach the destination is not silently called success.
A clean recording-limit outcome means capture stopped as configured, not route completion.

## Measured results

| Episode | Recorded frames | Outcome | Route progress | Crash / off-road transitions |
|---|---:|---|---:|---:|
| `expert-rgb-001` (SC, seed 0) | 250 | Recording limit | 42.37% | 0 / 0 |
| `expert-rgb-002` (C, seed 2) | 229 | Arrived | 96.45% | 0 / 0 |
| `expert-full-turn-001` (SC, seed 0) | 586 | Arrived | 98.59% | 0 / 0 |

MetaDrive's destination condition can trigger before the numeric route-progress
value reaches 100%. Report both the arrival flag and the raw percentage; do not
rewrite progress to 100%.

The longer completed route had 244 frames with |steering| >= 0.05, mean recorded
speed 19.78 km/h, and 321.58 m of observed path distance. This distance sums motion
between recorded pre-action positions; it excludes warmup and the final transition.

The corrected recordings contain 1,065 records across **two distinct routes**.
There are 971 unique image hashes and 94 repeated image records. No exact image
hashes were shared across the two route identities in this check.

The partial and full SC recordings represent the same route and overlap. Do not
count them as independent routes or put them in different dataset partitions.
For later training, prefer the complete recording instead of weighting overlapping
observations twice.

Current summaries are in `results/expert-data/`. These are descriptive data checks,
not steering prediction scores or trained-model driving benchmarks.

## Before model work

- Test representative turns and controlled obstacle/traffic scenarios separately.
- Collect more diverse road layouts, steering directions and repeated episodes.
- Freeze grouped train/validation/test routes before model tuning.
- Audit duplicate/near-duplicate observations across partitions.
- Avoid overstating unseen-road generalization: procedural layouts may share an
  initial straight segment even when their route identities differ.
- Keep future sequence windows within one episode and never bridge missing frames.

All current navigation commands are `forward`: road curvature does not necessarily
produce a left/right intersection instruction. We have not validated branching
navigation, obstacles, weather variation, or unfamiliar-condition performance.
Two layouts are insufficient for a defensible three-way route-held-out experiment.

Model implementation and training were authorized on November 27, 2026.
The original three recordings above remain historical pipeline evidence.
The expanded corpus, fixed grouped partitions and model protocol are documented in
`model_experiment.md`; `data/processed/research-v1.json` is the frozen source of truth
for the first model comparison.
