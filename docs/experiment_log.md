# Experiment log

The initial sections record simulator and collector milestones. The first trained
model comparison was completed on November 27, 2026, as recorded below.

## Model experiment 01: November 27, 2026

The user authorized autonomous model preparation and training. Twelve declared
new expert scenarios reached their destinations and passed independent validation.
Together with the two complete original routes, the frozen corpus contains 7,229
records across 14 route identities. Eight routes train, three validate and three
test, with route seed 1729. The overlapping partial recording is omitted. There
are no exact cross-partition raw-image or preprocessed-image hash matches.

All models use the same consecutive-window endpoints; test scoring has 2,154
decisions. Only CNN-LSTM receives the five-frame visual history. CPU training uses
seed 42. Validation route-macro MAE selects checkpoints and the augmented CNN
deployment candidate before test scoring.

| Approach | Test MAE | Test RMSE | Test route-macro MAE | Test turning MAE |
|---|---:|---:|---:|---:|
| Always straight | 0.04094 | 0.10117 | 0.04041 | 0.08470 |
| Training mean | 0.04136 | 0.09877 | 0.04110 | 0.07229 |
| Random Forest | 0.03396 | 0.09545 | 0.03335 | 0.04567 |
| CNN baseline | 0.05556 | 0.10698 | 0.05566 | 0.05316 |
| CNN with reflection | 0.03213 | 0.09402 | 0.03197 | 0.03969 |
| CNN-LSTM | 0.04402 | 0.10776 | 0.04340 | 0.04030 |

Units are normalized MetaDrive steering commands in [-1, 1], not degrees.
The augmented CNN lowers test route-macro MAE by 20.9% relative to zero steering
and 42.6% relative to the baseline CNN. Turning MAE falls 53.1% relative to zero
steering. CNN-LSTM does not win this experiment; its negative result is retained.
No multi-seed significance or real-world generalization claim is made.

Sixteen saturated expert commands (|steering| >= 0.95) account for 82.7% of the
selected model's squared test error. This motivates inspection of policy
transitions/recovery behavior, not removal or relabeling of inconvenient records.
All frames remain in the scores. The separate closed-loop evaluator uses the
fixed speed controller and reports every route outcome, including off-road failures.

Evidence: `results/model-v1/`, `data/processed/research-v1.json`,
`config/model_experiment.json`, `requirements-ml-lock.txt`, and
`notebooks/NeuroDrive_Model_Comparison.ipynb`. Setup details are in
`docs/model_experiment.md`. Earlier statements below that no training existed
refer to their historical collection milestones.

### Completed closed-loop check

| Held-out scenario | Zero steering | Augmented CNN | Native CNN progress |
|---|---|---|---:|
| CSC / seed 17 | Off-road, 17.82% | Off-road | 15.98% |
| SCC / seed 16 | Off-road, 24.41% | Arrived, no crash/off-road | 99.09% |
| SC / seed 18 | Off-road, 45.42% | Arrived, no crash/off-road | 98.56% |

The selected CNN reached the destination in two of three scenarios; the reference
reached none. These are single runs on three fixed empty-road scenarios, not a
robust success-rate estimate. The failed CNN route remains in the report. Model
steering used camera images, current speed and navigation instruction, with no IDM
steering, lidar input or corrective takeover. Route identities matched the frozen
test manifest. The speed-only controller was identical for both approaches.
Per-decision traces, all six reports and recorded RGB frames are in
`results/closed-loop-v1/`. Native arrival progress is preserved rather than set
to 100%. No model tuning followed the test results.

## MetaDrive hardware feasibility

The source revision `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1` passed a
60-step scripted control/RGB-camera check on the Apple M4 Mac. The published
PyPI release failed window creation; source installation used upstream macOS
graphics settings. The successful control check measured 11.39 m displacement,
2.36 degrees heading change, and braking from 14.91 to 0.05 km/h.
Mean environment-step throughput was 11.96 steps/s in one empty-road scene.
A repeat of the final script reproduced identical motion results at 11.89 steps/s.
The repeat report and dependency snapshot are in `results/metadrive-smoke-003/`.

An earlier larger scripted steering input left the road and failed the test.
This was a simulator/control setup check, not a trained-model experiment.
Details and reproduction commands are in `metadrive_setup.md`.

## Development verification

The Mac environment passed 146 unit tests after collection/validation and obstacle
reference additions. These are software
checks, not measurements of steering accuracy, route completion or live CARLA
compatibility. Lint, formatting and command-line checks passed. The simulator
command explicitly rejects unsupported macOS execution with a nonzero exit status.

## Expert dataset and turning-route validation

This is expert-controller validation, not learned-model evaluation.

| Recording | Map / seed | Frames | Outcome | Native route progress |
|---|---|---:|---|---:|
| `expert-rgb-001` | SC / 0 | 250 | Recording limit | 42.37% |
| `expert-rgb-002` | C / 2 | 229 | Arrived | 96.45% |
| `expert-full-turn-001` | SC / 0 | 586 | Arrived | 98.59% |

All three corrected episodes passed offline validation. Both arrived runs had
zero detected crash and off-road transitions. The full SC route had 321.58 m of
observed path distance, 19.78 km/h mean recorded speed and 244 turning frames at
the descriptive |steering| >= 0.05 threshold.
Collection took 104.62 seconds of wall-clock time for the full SC route.

The total 1,065 records contain 971 unique image hashes. The 94 repeated image
records are within the same route identity; no exact image hashes were shared
across the two identities. The partial/full route recordings must not be split
between training and evaluation.

An initial collector configuration used a key absent from MetaDrive's accepted
environment configuration and failed explicitly. Lane-change control was instead
set on the expert policy. Image inspection then found that native CPU camera arrays
are BGR. The conversion was fixed and corrected episodes recollected. Earlier
diagnostic recordings are rejected by the current validator.

See `dataset.md` and `results/expert-data/validated-summary.json` for methodology
and evidence. No model architecture, training or optimization has started.

The final scripted camera/control smoke test passed again after shared BGR-to-RGB
conversion, with unchanged motion results and 10.10 environment steps/s. See
`results/metadrive-smoke-rgb-001/report.json`. Dependencies in both environments
passed `pip check`; installed collection/validation commands passed checks.

## Stationary-vehicle stopping reference

The user selected stopping behind a stationary vehicle rather than overtaking.
This is expert-controller/scenario validation, not a model experiment.

Before execution, acceptance was fixed at a 300-decision timeout, at least 2 m
approach, peak speed at least 3 km/h, obstacle detection and braking, minimum
bumper clearance of 2 m, and speed at or below 0.5 km/h for 20 consecutive
decisions. Collision, leaving the lane/road or obstacle movement fails the test.
Decisions are 0.1 simulation seconds apart.

On map S / seed 0, the ego and fixed obstacle spawn in the same straight lane
25 m apart by centre. Randomized spawning, traffic and lane changing are disabled.
The expert targets 20 km/h and supplies all steering and longitudinal actions;
no emergency-brake override is applied.

| Run | Outcome | Decisions | Peak / final speed (km/h) | Minimum gap (m) | Held stop (s) |
|---|---|---:|---:|---:|---:|
| `obstacle-stop-003` | Safe stop | 106 | 13.47 / 0.11 | 5.52 | 2.0 |
| `obstacle-stop-repeat-001` | Safe stop | 106 | 13.47 / 0.11 | 5.52 | 2.0 |

Both runs approached 14.96 m, applied 54 braking decisions, detected the obstacle
and had no collision or off-road event. The obstacle's recorded displacement and
speed were zero. Corrected RGB evidence shows the stationary vehicle ahead at the stop.
The repetitions reproduced identical motion measurements in one scenario.

Two initial setup failures are retained: `obstacle-stop-001` rejected insufficient
lane length after MetaDrive overrode the general spawn setting; `obstacle-stop-002`
failed obstacle stationarity. The configuration now uses per-agent spawning with
randomization disabled and a zero-mass static chassis. Acceptance thresholds were
not relaxed to make the test pass.

The IDM policy receives privileged lidar/world state. These results do not prove
vision-only obstacle detection, learned braking, overtaking or traffic safety.
The telemetry/images are diagnostic evidence, not added training episodes.
Commands and exact criteria are documented in `metadrive_setup.md`.

## Required records for future experiments

For each baseline, improvement or comparison, record:

- Question/hypothesis and responsible team member.
- Dataset version and fixed route/episode partitions.
- Model, preprocessing, auxiliary inputs and temporal history.
- Configuration, random seeds, dependency versions and execution hardware.
- Change from the baseline; isolate one major variable where practical.
- Training duration, validation-selection rule and saved checkpoint.
- Offline metrics and repeated closed-loop scenario results, including failures.
- Interpretation, limitations and links to the generated evidence.

Do not enter estimated or invented performance values. Keep generated datasets,
checkpoints and results outside Git as described in the README.
