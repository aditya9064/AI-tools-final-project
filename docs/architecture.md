# NeuroDrive architecture

## Current implementation

MetaDrive is the active simulator. `scripts/metadrive_smoke_test.py` verifies
camera capture and scripted controls. The expert collector and offline validator
provide a working validated-data pipeline. `src/neurodrive/models/` now implements
grouped dataset freezing, shared preprocessing, Random Forest, CNN, augmented CNN,
CNN-LSTM, training, checkpoint reload and offline comparison.
The stationary-obstacle reference test reuses the collector's environment settings,
RGB capture and once-per-decision expert action selection.
See `metadrive_setup.md` and `dataset.md`.
The research protocol is in `model_experiment.md`. Learned steering is evaluated
separately by `src/neurodrive/evaluation/learned_drive.py` using a fixed speed-only
controller, without IDM steering or lidar inputs to the model.

```text
Pinned MetaDrive installation
  └── Explicit expert action selection → EnvInputPolicy applies selected action
        ├── Pre-action RGB camera, speed and navigation instruction
        ├── BGR-to-RGB conversion; visual navigation overlays disabled
        ├── Consecutive observation/action transition checks
        ├── Episode/route metadata, PNGs and JSONL samples
        └── Offline integrity checks and descriptive data-quality report

Same simulator/camera/control settings
  └── Fixed straight-lane vehicle → IDM expert stopping reference
        ├── Per-step speed, bumper gap, obstacle stationarity and action telemetry
        ├── Sustained-stop, approach, braking and failure acceptance checks
        └── Diagnostic RGB images and report (not training episodes)
```

### Legacy CARLA utilities

```text
Command-line tools / script wrappers
  ├── environment diagnostic (no CARLA import)
  ├── read-only connection and version check
  └── scripted camera/vehicle smoke demo
        ├── dedicated-server acknowledgment
        ├── synchronous world and fixed physics timestep
        ├── vehicle and front-facing RGB camera
        ├── exact camera/world frame and timestamp checks
        ├── PNG + JSONL records + metadata
        └── cleanup and original world-settings restoration
```

- `src/neurodrive/diagnostics.py`: OS, Python, disk and installed-package report.
- `src/neurodrive/simulator/client.py`: optional CARLA import and strict 0.9.16
  client/server checks. Unsupported platforms fail explicitly.
- `src/neurodrive/simulator/demo.py`: bounded scripted control and camera capture.
- `src/neurodrive/cli.py`: arguments, logging and process exit status.
- `config/simulator.json`: camera and scripted-demo configuration.
- `tests/`: fake-API unit tests; no live simulator integration tests yet.

The Mac now runs MetaDrive camera capture and expert collection, as well as local
development and CPU model training on recorded data. Official CARLA commands
require a supported x86-64 Windows/Linux host and remain optional legacy utilities.
PyTorch and scikit-learn are isolated in `.venv-ml` with a recorded dependency lock.

## Research pipeline

```text
MetaDrive expert → validated episode recordings → preprocessing and grouped splits
             → Random Forest / CNN / CNN-LSTM → offline comparison
             → learned steering + shared speed controller → closed-loop comparison
```

### Experimental invariants

- Expert agents create demonstrations, not learned-model evaluation steering.
- Training labels must describe the action selected for the corresponding
  observation. The existing smoke demo records a different timing relationship:
  control before tick, observation after tick. Do not reuse it as an expert collector.
- Training and inference must share preprocessing and input definitions.
- Models receive equivalent relevant speed/navigation information. CNN-LSTM's
  additional temporal history must be disclosed in comparisons.
- Route/episode grouping prevents adjacent-frame leakage. Sequence windows cannot
  cross episode boundaries or bridge missing frames.
- Evaluation uses the same scenarios, vehicle, speed policy and failure criteria.
- Validation selects improvements; held-out test routes are not tuning data.
- Failed trials remain in the results. Software tests are not driving benchmarks.

## Milestone boundaries

The scripted smoke demo is not an expert collector or model inference loop.
The separate expert collector uses MetaDrive routing and records simulator-reported
collision/off-road outcomes. Separate model modules freeze dataset partitions and
implement training; the learned evaluator uses the shared speed-only policy
`clip(0.15 * (20 - speed_kmh), -1, 1)`. Offline prediction and closed-loop driving
remain different evidence categories.
One stationary-vehicle stopping reference is implemented and reproduced. It uses
the expert's lidar/world-state inputs, not camera-only learned obstacle detection.
Moving traffic, overtaking, camera-based obstacle recognition and learned braking
remain outside this milestone. Model comparisons use the recorded corpus and the
fixed protocol; generated reports establish actual outcomes, not code existence.
