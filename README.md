# NeuroDrive

## Week 14 check-in and project files

- [One-page Week 14 writeup](deliverables/NeuroDrive-Week14-Writeup.docx)
- [Seven-slide animated check-in presentation](deliverables/NeuroDrive-Week14-CheckIn.html)
- [Full animated research presentation](deliverables/NeuroDrive-Presentation.html)
- [Data, trained models and results download and restoration](docs/github-artifacts.md)

Download the HTML presentations and open them locally to use their embedded
animations, evidence and videos. The GitHub source view does not execute HTML.
Large datasets and experiment outputs accompany this repository as assets of the
`neurodrive-week14-2026-11-30` release.

Simulator-only behavioral-cloning research comparing classical and deep-learning
steering models in MetaDrive. Learned steering will eventually use a shared
rule-based speed controller. No real-vehicle integration is supported.

**Current milestone:** model preparation and the first reproducible research
experiment, authorized on November 27, 2026. The project now includes Random Forest,
CNN, augmented CNN and CNN-LSTM implementations, a frozen-route dataset pipeline,
offline comparison and a separate learned-steering simulator evaluator.
The first completed experiment selected the augmented CNN using validation. It
reduced held-out route-macro steering error 20.9% relative to zero steering and
reached the destination on two of three single-run held-out simulator routes.
The remaining route failed off-road; all outcomes are preserved.
See [the model experiment protocol](docs/model_experiment.md). Completed evidence
is written under `results/model-v1/`; do not infer success from implementation alone.

### Model research environment

The isolated `.venv-ml` environment contains the ML and pinned simulator packages.
`requirements-ml-lock.txt` records the exact tested dependencies. The existing
development and simulator environments remain available.

```sh
.venv-ml/bin/python -m pytest
.venv-ml/bin/python -m neurodrive.models.train \
  --dataset data/processed/research-v1.json \
  --output results/model-reproduction --epochs 30 --seed 42
```

Use a new output directory. The notebook is
`notebooks/NeuroDrive_Model_Comparison.ipynb`; the local visual report is
`results/model-v1/report/index.html`. Dataset, checkpoints and generated results
are stored in the versioned GitHub release assets; see the restoration guide above.

## Separate city CNN experiment

The opt-in Meridian Quarter scenario uses actual X/T street geometry and procedural
buildings. Its city-learning extension trains a navigation-conditioned CNN for
steering and desired speed, with proportional throttle/brake tracking. Expert
annotations and interventions are training-only; the city evaluator has no ego
expert or emergency override in `city-cnn` mode.

See [the city learning method](docs/city_learning.md) and the generated local report
at `results/city-learning/index.html` for actual driving outcomes, videos, training
versions and preserved failures. This is known-route adaptation, separate from
the original benchmark; no unseen-city or real-vehicle claim is made.

## Active simulator: MetaDrive

Suitable CARLA hardware is unavailable. MetaDrive has passed live camera/control
tests and expert-data collection on the Mac.
See [MetaDrive setup and acceptance checks](docs/metadrive_setup.md) for the pinned
source installation and reproducible test, and [dataset methodology](docs/dataset.md)
for collection commands, label timing, validation and actual expert results.
Existing CARLA utilities remain as legacy references; they are not the active pipeline.

## Legacy CARLA platform and installation reference

Official CARLA server packages support Windows 10/11 and Ubuntu 20.04/22.04.
The 0.9.16 PyPI client wheels actually published are for x86-64 Windows/Linux,
Python 3.10, 3.11 and 3.12. Use **Python 3.10** for this project.
Neither the server nor the official client wheel is available for macOS/Apple
Silicon. A Mac therefore cannot run these simulator commands as a remote client
using the official wheel; execute them on the supported host.

The official recommendation is a dedicated GPU equivalent to an NVIDIA RTX 2070
or better with at least 8 GB VRAM, and approximately 20 GB simulator disk space.
Allow extra space for unpacking, recordings, datasets and checkpoints. These are
recommendations, not a guarantee of performance. The available ThinkPad has
integrated Intel Graphics; it is not our CARLA simulator host.

### Mac development (no simulator or ML dependencies)

```sh
/opt/homebrew/bin/python3.10 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,data]"
.venv/bin/neurodrive-doctor
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

`requirements.txt` is an alternative development install:
`python -m pip install -r requirements.txt` in the selected virtual environment.
Do not install the `simulator` extra on macOS; pip has no matching official wheel.

### Windows simulator host (PowerShell)

Before downloading CARLA, collect hardware information:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, OSArchitecture
Get-CimInstance Win32_ComputerSystem | Select-Object Model, TotalPhysicalMemory
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-PSDrive -PSProvider FileSystem
py -0p
```

Also inspect **Task Manager > Performance > GPU > Dedicated GPU memory** and share
the GPU model, dedicated VRAM and RAM. Do not equate shared graphics memory with
dedicated VRAM. CIM's AdapterRAM field can misreport modern GPUs, so it is not used.
The commands above inspect the Windows host, not this Mac.

After confirming adequate hardware, install 64-bit Python 3.10 and download/extract
the **0.9.16 Windows UE4 package** from the official release below, outside this repo.
From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[simulator,dev]"
.\.venv\Scripts\neurodrive-doctor.exe
```

In another terminal, launch `CarlaUE4.exe` from its extracted directory. Do not
enable no-rendering mode: RGB cameras need rendering. Start with the packaged
default map; the smoke test does not load or assume Town01.

```powershell
.\.venv\Scripts\neurodrive-smoke.exe
.\.venv\Scripts\neurodrive-camera-demo.exe --exclusive-server --config config/simulator.json --output results/smoke-001
```

Equivalent script entry points are
`python scripts/carla_smoke_test.py` and
`python scripts/camera_drive.py --exclusive-server --config config/simulator.json --output results/smoke-001`.
Run them after installing the package. For a supported Ubuntu x86-64 host, create
the same Python 3.10 environment, install the same extra, launch `./CarlaUE4.sh`,
and use `.venv/bin/neurodrive-smoke` / `.venv/bin/neurodrive-camera-demo`.

Client and server must both report exactly `0.9.16`. The versioned quick-start
page still contains old 0.9.15 examples; use the explicit **0.9.16 release**, not
those stale example download/wheel names.

## What the tests do

- `neurodrive-doctor`: read-only OS/Python/disk/package report; wheel support is
  not proof that GPU hardware is sufficient.
- `neurodrive-smoke`: connects, checks both versions, reports map/frame. It does
  not tick, load maps, spawn actors or change world settings.
- `neurodrive-camera-demo`: requires a **dedicated server** with no other ticking
  clients, expert agents or Traffic Manager. It refuses an already-synchronous
  world and no-rendering mode. It changes global world settings temporarily.
- The demo spawns a vehicle and RGB camera, uses a 0.1-second fixed timestep with
  compatible physics substeps, brakes for 5 ticks, applies scripted throttle/
  steering for 20 ticks, then brakes for 5 ticks. This is **not autonomous driving**.
- Every image must match the tick frame, snapshot timestamp, configured dimensions
  and BGRA buffer size. PNGs, frame/control JSONL and run metadata are saved to a
  **new** output directory. Success is written only after cleanup finishes.
- On normal completion, runtime error or Ctrl-C, cleanup attempts to stop/destroy
  the camera, brake/destroy the vehicle and restore original world settings.
  Cleanup errors produce failure, not success. Hard process termination, a network
  loss or a crashed server can prevent cleanup; restart that dedicated server.

The demo has no route following, obstacle avoidance, collision/off-road scoring or
speed regulation. Inspect the spawn area before running; use a different
`spawn_index` in a copied config if occupied. Keep this bounded test in an empty
simulation. Its images are **not an expert training dataset**; the record associates
the control applied before a tick with the observation after that tick. A future
behavioral-cloning collector must explicitly implement observation-to-next-action
timing instead of reusing these labels.

Do not expose CARLA ports publicly. For a trusted private network, `--host`,
`--port` and `--timeout` are available; the default ports are 2000 and 2001.
Use a unique output directory for each run. Generated data, results and model
checkpoints are ignored by Git.

## Development and next milestones

```sh
.venv/bin/python -m pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Tests use a fake CARLA API. They validate logic and cleanup but **cannot establish
actual CARLA compatibility, sensor rendering, vehicle motion or driving quality**.
Live smoke and camera tests on the Windows host are a required next gate.

See [project status and phased checklist](docs/PROJECT_STATUS.md),
[architecture](docs/architecture.md), and [experiment log](docs/experiment_log.md).
Training dependencies are optional under the `ml` extra and isolated in `.venv-ml`.
The complete pinned research environment is recorded in `requirements-ml-lock.txt`.

## Verified installation references

- [Official 0.9.16 quick start](https://carla.readthedocs.io/en/0.9.16/start_quickstart/)
- [Official 0.9.16 release / UE4 packages](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
- [Published 0.9.16 client wheels](https://pypi.org/project/carla/0.9.16/#files)
- [Synchronous mode, camera delay and physics substeps](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)
- [0.9.16 Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)
