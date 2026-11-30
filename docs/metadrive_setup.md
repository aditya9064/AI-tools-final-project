# MetaDrive feasibility on the Mac

## Installation

The PyPI 0.4.3 release failed to create a rendering window in our Mac test.
Current upstream source includes macOS-specific OpenGL/MSAA settings that the
published release lacks. Use the exact source revision and tested dependencies
in `requirements-metadrive.txt`, not an unpinned main branch or the PyPI release.

Create a separate environment from the repository root:

```sh
/opt/homebrew/bin/python3.10 -m venv .venv-metadrive
.venv-metadrive/bin/python -m pip install -r requirements-metadrive.txt -e ".[data]"
.venv-metadrive/bin/python -m pip check
.venv-metadrive/bin/python -m scripts.metadrive_smoke_test --output results/metadrive-smoke-001
```

Use a new output directory for every run. Installation may download simulator
assets on first launch. No CUDA or PyTorch installation is needed for this check.
Do not replace the original development environment yet.
Run the module command from the repository root; it is the tested entry point.

The initial verification used an isolated session environment. A persistent
workspace-local `.venv-metadrive` has now also been installed and used for a
complete expert route. Neither environment installs packages globally.

## Acceptance check

The bounded script opens a 640x360 window and captures 160x90 RGB observations
on one empty straight road. Over 60 steps it applies scripted acceleration,
steering and braking. It requires:

- Correct image shape, finite pixels, nonblank images and changing observations.
- More than one metre of displacement.
- More than 0.5 degrees of heading change during the steering phase.
- Reduced speed after the braking phase.
- No premature episode termination.

Images and a JSON report are saved. The report is written only after the run and
environment cleanup succeed. Failures raise explicit errors and do not produce a
success report; partial output must not be treated as training data.

The Mac rendering path uses a visible window. These tests do not establish truly
headless camera capture, Windows performance, complex-road driving, or model quality.
The scripted smoke test leaves default visualization flags enabled and is not a
data collector. Before expert-data collection, disable or explicitly justify
visual guidance so models do not accidentally learn from privileged information.

The expert collector disables navigation marks, lines, arrows and the interface.
Camera inspection also identified a CPU color-order issue: MetaDrive's raw buffer
is BGR. The shared conversion now saves true RGB. The blue-looking line in early
images was a color-swapped yellow road marking, not proof of a navigation overlay.
Early smoke images are diagnostic-only. Corrected expert images are separately
recorded and checked. See [dataset methodology](dataset.md).

## Live results

The initial acceleration-only check passed on macOS 15.7.9 / Apple M4 / Python
3.10.19 using MetaDrive source revision
`fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`, Panda3D 1.10.16 and NumPy 2.2.6.
It captured three valid RGB images and moved 14.76 metres over 60 steps.
Mean environment-step time after five warmup steps was 85.20 ms (11.74 steps/s).

This is a single feasibility measurement, not a robust performance benchmark.
The preserved smoke script also passed the steering/braking check:

- 60 steps, three valid 160x90 RGB images.
- 11.39 metres of displacement.
- 2.36 degrees of heading change during the steering phase.
- Speed decreased from 14.91 km/h to 0.05 km/h during braking.
- Mean environment-step time: 83.64 ms (11.96 steps/s), excluding five warmup steps.
- Report: `results/metadrive-smoke-002/report.json`.

A repeat using the final script passed with identical displacement, heading and
speed results. Throughput was 11.89 steps/s. Its report and full dependency snapshot
are in `results/metadrive-smoke-003/`. This repeat supports reproducibility of the
single scenario, not performance across other roads or hardware.

After the BGR-to-RGB correction, the final scripted smoke test also passed in the
workspace environment. Motion results were unchanged; measured throughput was
10.10 steps/s. Its corrected images and report are in
`results/metadrive-smoke-rgb-001/`. Runtime varies between runs; these measurements
are not model-inference latency.

An earlier scripted steering attempt used a larger constant steering value (0.1)
and left the road at step 49. It failed explicitly and produced no success report.
The bounded control smoke test now uses 0.03; this adjustment is not model tuning
and must not be counted as a learned-model improvement.

## Stationary-vehicle stopping reference

From the repository root:

```sh
.venv-metadrive/bin/python -m neurodrive.evaluation.obstacle_stop \
  --output results/obstacle-stop-new --seed 0
```

Use a new directory. This opens a visible window using the collector's camera,
physics and overlay settings. It places the ego at longitude 5 m on lane
`(">>", ">>>", 0)`, disables randomized spawning and places one vehicle 25 m ahead.
The obstacle has a zero-mass static chassis so Bullet suspension cannot move it.
There is no random traffic, lane changing, external emergency braking or trained model.
The IDM expert uses simulator lidar/world state and targets 20 km/h.

Acceptance requires genuine approach of at least 2 m, peak speed of at least
3 km/h, obstacle detection, braking, at least 2 m bumper clearance throughout,
and speed at or below 0.5 km/h for 20 consecutive decisions (2 simulation seconds).
Collision, leaving the lane/road, moving the obstacle, unsafe clearance or failure
to stop within 300 decisions fails explicitly. The bumper gap is measured along
this straight lane; the test is not designed for turning or angled obstacles.

`report.json` preserves criteria and outcome; `trajectory.jsonl` contains post-step
speed, gap, approach, actions, obstacle motion and failure flags. `rgb-000.png`
and `rgb-030.png` are pre-action observations; `rgb-stopped.png` is captured after
the successful stopping transition. This is diagnostic evidence, not a collector
episode compatible with the dataset validator. Objects and environment are cleaned
up on normal execution, failure and interruption.

Both seed-0 runs passed with identical measurements:

- 106 decisions; 14.96 m approach; peak speed 13.47 km/h.
- Final speed 0.11 km/h; final/minimum bumper clearance 5.52 m.
- 54 braking decisions and a 2-second sustained stop.
- No detected collision or off-road event; the obstacle remained stationary.

Evidence: `results/obstacle-stop-003/` and
`results/obstacle-stop-repeat-001/`. Two repetitions of the same scenario do not
establish generalization or a learned-model success rate.

The first setup attempt failed because MetaDrive's per-agent spawn configuration
overrode the general vehicle configuration. The second failed the stationarity
check before the obstacle chassis was assigned zero mass. Their failed reports
remain in `results/obstacle-stop-001/` and `results/obstacle-stop-002/`.
Neither failure is silently relabeled as successful.

## References

- [Official installation instructions](https://metadrive-simulator.readthedocs.io/en/latest/install.html)
- [Camera observations](https://metadrive-simulator.readthedocs.io/en/latest/obs.html)
- [Vehicle action interface](https://metadrive-simulator.readthedocs.io/en/latest/action.html)
- [Exact upstream revision](https://github.com/metadriverse/metadrive/tree/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1)
