# Meridian Quarter: opt-in city scenario

This is a fictional procedural city on the existing pinned MetaDrive revision
`fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1` and the existing Mac environments.
No simulator upgrade, model training or major dependency installation is required.
Panda3D, Pillow and the existing FFmpeg installation render/encode the recording.

## Run

From the repository root, choose a new output directory:

```sh
.venv-metadrive/bin/python -m neurodrive.simulator.city \
  --config config/city.json --controller expert \
  --output results/city/my-city-run
```

For the separately labeled light-traffic expert reference:

```sh
.venv-metadrive/bin/python -m neurodrive.simulator.city \
  --config config/city.json --controller expert --light-traffic \
  --output results/city/my-city-traffic-run
```

For the existing augmented CNN, without retraining:

```sh
.venv-ml/bin/python -m neurodrive.simulator.city \
  --config config/city.json --controller cnn \
  --output results/city/my-city-ood-run
```

`--max-steps 20` is a bounded camera/control/encoding smoke test. It cannot establish
route completion. This entry point rejects output directories outside `results/city/`
and refuses to overwrite existing runs. It opens a visible simulator window on the Mac.

## Geometry and rendering

- Actual `XST` road geometry: a four-way intersection, straight street and T junction.
- Two lanes per direction, sidewalks and built-in crossing geometry.
- Seed 30 generates 46 procedural buildings with textured facades.
- Every building's bounding circle is screened against all road-lane centerlines
  sampled at 1 m, the largest lane half-width and an additional 1 m allowance.
  Minimum conservative building-to-lane clearance in this scene is 6.052 m.
- Buildings are visual scenery without physics collision bodies. They do not occupy
  drivable lanes or provide a physical building-collision benchmark.
- Near-flat terrain uses `height_scale=0.1`; exactly zero triggers a singular
  transformation in this pinned renderer. Facades use explicit unlit texture state
  because these procedural meshes do not have imported glTF/PBR materials.
- Each MP4 shows actual chase-camera rendering plus a same-state front-camera inset.
  CPU BGR buffers are converted to RGB. No generated or reconstructed driving footage.
- MP4: H.264, 960x640, 10 frames/s. Capture every two decisions means 2x simulation
  playback; a two-second final-state hold follows the run. The on-screen clock shows
  simulation time. A video decode check is separate from simulator outcome validation.

## Measured outcomes

| Run | Controller | Outcome | Decisions | Simulated time | Native progress |
|---|---|---|---:|---:|---:|
| `expert-empty-002` | IDM expert reference | Arrived, no detected collision/off-road | 419 | 41.9 s | 97.82% |
| `cnn-ood-001` | Existing augmented CNN | Off-road, no detected collision | 232 | 23.2 s | 33.75% |
| `expert-light-traffic-002` | IDM expert, verified traffic | Arrived, no detected collision/off-road | 454 | 45.4 s | 97.81% |

The empty-city expert traveled 204.68 m between recorded post-step positions, at a
mean pre-action speed of 17.58 km/h. It recorded 161 forward, 127 left and 131 right
navigation decisions, unlike the original forward-only training corpus. Arrival
progress is preserved as reported rather than rewritten as 100%.

The existing CNN's city trial is out of distribution: new intersections, streetscape,
lane count, non-forward navigation and target speed. It was not trained or optimized
on these city results. The expert's privileged routing/lidar policy is labeled
separately and is not evidence that the learned model can drive the city.

The light-traffic flag uses density 0.05 with built-in `respawn` mode. The earlier
trigger-mode attempt at 0.05 rounded each short block's vehicle count to zero; that
attempt is retained as a no-traffic diagnostic, not a verified traffic result.
The retry records actual active and moving vehicle counts. See the completed
`expert-light-traffic-002/report.json` for its precise outcome and counts.
It recorded a peak of 10 active vehicles and 10 moving above 1 km/h, with a
mean ego speed of 16.22 km/h. Its MP4 lasts 24.7 seconds including the final hold.

## Evidence and original-benchmark isolation

- Primary actual-run video: `results/city/expert-empty-002/run.mp4` (23.0 seconds).
- City-only report: `results/city/index.html`.
- Per-run `report.json`, `scene.json`, `trajectory.jsonl`, snapshots and FFmpeg log
  preserve parameters, source hashes, controls, outcomes and video path.
- `results/city/summary.json` includes every attempt, MP4 metadata, full-decode checks
  and hashes. `scripts/build_city_report.py` rebuilds that separate report.
- The terrain failure, early silhouette captures and zero-vehicle traffic attempt
  remain preserved. No failed outcome was silently overwritten or relabeled.
- The original S/C-only collector, frozen dataset, report, checkpoints, benchmark
  results and research bundle remain unchanged. SHA-256 checks compare 602 protected
  files against `results/city-integrity-before.json`.
- City runs are explicitly `benchmark_eligible=false` and are not behavioral-cloning
  episodes. They are not added to `data/raw` or any certified benchmark partition.

This is one fictional map and one run per demonstrated controller/tier. The
intersections are unsignalized; there are no tested pedestrian, traffic-light,
right-of-way, traffic-safety or real-vehicle claims.

[MetaDrive's procedural map documentation](https://metadrive-simulator.readthedocs.io/en/latest/rl_environments.html)
describes the X and T blocks used here; implementation was checked against the
installed pinned source rather than assuming current upstream behavior.
