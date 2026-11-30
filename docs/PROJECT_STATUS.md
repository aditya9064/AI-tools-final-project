# NeuroDrive project status

## Current milestone: trained steering-model comparison, November 27, 2026

Model preparation and training were explicitly authorized. Four trained approaches
and two trivial references now have saved offline results in `results/model-v1/`.
The augmented CNN was selected using validation route-macro MAE before test scoring.
Its test MAE is 0.03213, RMSE 0.09402, route-macro MAE 0.03197 and turning MAE
0.03969 in normalized steering-command units, not degrees. Test route-macro MAE is
20.9% lower than zero steering; turning MAE is 53.1% lower. These are single-seed
offline results, not autonomous-driving qualification.

The frozen corpus has 7,229 frames across 14 route identities: eight train,
three validation and three test. The overlapping partial SC recording is omitted.
No exact raw or postprocessed image matches were found across partitions.
The common five-frame-window endpoint protocol scores 2,154 test decisions.

The interactive report, analysis notebook, checkpoint files, training histories,
fixed protocol and source hashes are prepared. A separate closed-loop check
compares the validation-selected CNN with zero steering using a shared speed-only
controller. Outcomes, including off-road failures, are retained separately.
See `model_experiment.md` and `experiment_log.md` for evidence and reproduction.

The completed single-run closed-loop check reached the destination on two of three
held-out routes with the augmented CNN; zero steering reached none. One CNN run
left the road. Successful native arrival progress was 99.09% and 98.56%, with no
detected crash/off-road event. All six outcomes and recorded comparisons are saved
in `results/closed-loop-v1/` and the report. This is bounded simulation evidence.

Individual model ownership remains unassigned. The stored proposal describes
Udacity data; reconcile that scope with the implemented MetaDrive study before
submission. Do not tune further against the frozen v1 test outcomes.

## Historical foundation status before model work

The following records the earlier simulator/collection milestone. Its statements
about absent models, pending splits and paused training are superseded by the
current research update above. The detailed measurements remain historical evidence.

The group has three members and has selected NeuroDrive. Individual model
ownership is not yet finalized. Proposal preparation is deferred until requested.
The original professor assignment has been reviewed.

### Implemented

- Installable Python package with optional CARLA dependencies.
- Read-only environment diagnostic and CARLA connection/version smoke test.
- Bounded scripted vehicle/RGB-camera demo with exact frame checks.
- Actor cleanup and world-settings restoration on normal and exceptional exits.
- Tests using a fake CARLA API; these do not require a simulator.
- Configuration and setup instructions in the repository README.
- MetaDrive expert collector with pre-action image/steering labels.
- Shared CPU BGR-to-RGB conversion and disabled visual navigation aids.
- Offline episode validation, image checksums and descriptive data-quality reports.
- Bounded stationary-vehicle stopping test with telemetry, RGB evidence and cleanup.

### Verified locally

- macOS 15.7.9, Apple M4, 16 GB unified memory.
- Isolated Python 3.10.19 environment with development dependencies.
- 146 unit tests passed after collection, validation and obstacle-test additions.
- Ruff lint and formatting checks passed.
- Installed diagnostic and all four CLI/script help entry points passed checks.
- Simulator command correctly returned a nonzero exit status and an explicit
  unsupported-platform message on this Mac.
- No CARLA or PyTorch package is installed in this environment.

Local foundation validation is complete. No live simulator or model results have
been established for CARLA. MetaDrive has now passed a live feasibility test,
described below. No learned-model results exist.

### MetaDrive alternative

CARLA cannot be supported by the available laptops under its recommended hardware
configuration, and no other simulator host is available. The group requested an
alternative.

- An isolated MetaDrive source installation passed a live test on the Apple M4 Mac.
- RGB images were rendered and visually inspected.
- Two 60-step scripted acceleration/steering/braking runs passed acceptance checks
  with identical motion results.
- The vehicle moved 11.39 m, changed heading by 2.36 degrees and slowed from
  14.91 km/h to 0.05 km/h.
- Measured environment throughput was 11.96 and 11.89 steps/s in this simple scene.
- The older PyPI release failed to create a window. The tested source revision
  includes upstream macOS graphics settings absent from that release.
- See `docs/metadrive_setup.md` for exact commands, dependencies and limitations.

This establishes Mac simulation and expert collection, not learned autonomous
driving, generalization, or Windows performance. Existing CARLA utilities remain
intact as legacy references; MetaDrive is the active collection pipeline.

### Expert data and full-route verification

- Three corrected recordings passed independent validation: 1,065 frames across
  two route identities, with 971 unique image hashes.
- The partial and full SC recordings overlap: 94 exact repeated image records.
  They must remain in the same partition, or the partial recording should be omitted.
- The C/seed-2 expert reached its destination after 229 recorded frames.
- The SC/seed-0 expert reached its destination after 586 recorded frames.
  Observed path distance was 321.58 m and mean recorded speed was 19.78 km/h.
- The full SC run contained 244 frames with |steering| >= 0.05.
- Neither completed run had a detected crash or off-road transition.
- The longer route collected in 104.62 seconds of wall-clock time on this Mac.
- Native route progress was 96.45% and 98.59% at arrival. Do not replace it with 100%.
- Raw CPU buffers were initially written with swapped colors. Earlier diagnostic
  captures lack the verified RGB declaration and are rejected by the current validator.
- Details and reproduction commands are in `docs/dataset.md`.
- The final corrected-color scripted smoke run also passed in the persistent
  workspace environment at 10.10 environment steps/s.

### Blockers and limitations

- Official CARLA 0.9.16 server packages and client wheels do not support this
  macOS/Apple Silicon environment.
- The ThinkPad has integrated Intel Graphics and 16 GB RAM; reported GPU memory
  is not evidence of sufficient dedicated VRAM for CARLA. MetaDrive has not yet
  been tested on Windows.
- The vehicle/camera scripts have not been exercised against a live CARLA server.
- No trained model, baseline prediction metrics or learned-driving results exist.
- Scripted demo recordings are not behavioral-cloning training data.
- MetaDrive requires a visible window in the tested Mac configuration.
- Straight/curve roads and one stationary-vehicle stop are validated.
  Intersections, moving traffic, overtaking and generalization remain untested.
- Current navigation instructions are all `forward`; turning-road data does not
  yet establish branching-navigation coverage.
- Two route layouts are not enough for a final route-held-out three-way split.

### Stationary obstacle: expert stop, not overtaking

- One fixed vehicle was placed 25 m ahead in the same straight lane.
- Both successful seed-0 runs approached 14.96 m and stopped with 5.52 m
  bumper-to-bumper clearance.
- Peak speed was 13.47 km/h; final speed was 0.11 km/h.
- Speed remained at or below 0.5 km/h for 20 consecutive decisions (2 simulation seconds).
- Each run completed after 106 decisions, with 54 braking decisions and no detected
  collision, off-road event or passing of the obstacle.
- The obstacle remained stationary and was detected by the expert's lidar.
- Reports, per-decision telemetry and corrected RGB images are saved in
  `results/obstacle-stop-003/` and `results/obstacle-stop-repeat-001/`.
- Earlier placement/physics setup failures are preserved, not counted as passes.

This is a rule-based reference check using lidar/world state. It does not establish
camera-only obstacle recognition, learned braking, or performance across scenarios.
The test records are not added to the behavioral-cloning dataset.

## Phased checklist

- [x] Review original assignment and confirm a three-member group.
- [x] Establish isolated Mac Python development environment.
- [x] Implement initial connection and scripted camera smoke-test logic.
- [x] Complete post-format local validation.
- [x] Verify MetaDrive RGB capture and basic controls on the Mac.
- [x] Implement and validate the initial dataset schema and observation/action timing.
- [ ] Finalize individual CNN, Random Forest and CNN-LSTM responsibilities.
- [x] Identify Windows graphics limitation and select MetaDrive instead of CARLA.
- [x] Pass live MetaDrive camera/control smoke tests on the Mac.
- [x] Collect and manually validate small expert-driving episodes.
- [x] Verify the expert reaches the destination on a complete turning route.
- [x] Verify stopping behind one stationary vehicle on a straight road.
- [ ] Test additional obstacle placements and light traffic as separate difficulty tiers.
- [ ] Define route/episode splits and a fixed evaluation protocol.
- [ ] Scale collection, perform EDA and train the minimally optimized baseline.
- [ ] Complete baseline writeup and required Week 14 check-in.
- [ ] Train comparison models and conduct controlled improvement experiments.
- [ ] Evaluate learned steering in repeated closed-loop scenarios.
- [ ] Investigate generalization and failure cases.
- [ ] Complete the notebook, reproduction instructions and presentation.

## Submission requirements

The original assignment requires a proposal with a dataset/source link, baseline
and short writeup, documented model iteration, classical/deep-learning comparison,
and a comparison model created/optimized by each member. The final notebook must
contain project code, preprocessing, EDA and model building.

Deadlines are Friday Week 11 (proposal), start of Week 14 lab (check-in), Week 15
lab (presentation), and Friday Week 15 (notebook). Actual calendar dates still
need to be confirmed. All materials are submitted to Canvas.

## Next collaborative step

Before model work, agree on evaluation/speed policy boundaries and collect additional
distinct layouts for grouped partitions. Additional obstacle scenarios and moving
traffic need separate checks; one reproducible stop is not a general driving benchmark.
All current recordings are development data, not a frozen test set.

Model work was authorized on November 27, 2026. Future tuning informed by v1 test
outcomes requires a new independent evaluation set and a separately versioned study.
