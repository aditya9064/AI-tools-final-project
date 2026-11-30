# Learning to drive Meridian Quarter

This is a separate, simulation-only adaptation experiment. The original S/C-road benchmark, its checkpoints, reports, and submission bundle are preserved. City episodes are not added to that study.

The city policy takes a front RGB image, measured speed, and the simulator's forward/left/right navigation instruction. A 190,554-parameter CNN shares a visual encoder across three instruction branches. It predicts steering and desired speed. A proportional actuator controller converts the CNN's desired speed to throttle/brake: `clip(0.2 * (desired_kmh - measured_kmh), -1, 1)`. The desired speed is learned and capped at 18 km/h. There is no ego expert, map-coordinate steering, lidar brake override, or scripted action sequence during evaluation. Other simulated cars use their normal simulator policies.

## Training and evidence

1. Collect complete expert episodes and small recovery perturbations. Each saved image precedes its label and action. Episode metadata and compressed arrays have integrity hashes.
2. Keep complete episodes together. Successful empty-city validation episode 1020 is separate from fitting; attempted validation traffic episodes 1021 and 1022 crashed even under the expert and are excluded, with their logs retained. Consequently, offline validation does **not** measure traffic performance.
3. Fit the direct-action CNN (v1). Its actual driving trials exposed low-speed stalls and failures despite small offline error.
4. Fit v2 with learned desired speed and proportional speed tracking. It completed the empty route, but went off road at a traffic-obscured left turn.
5. Collect v3 recovery examples by letting v2 act and querying the expert for labels at those states. A training-only supervisor switches to expert actions when deviations grow. All intervention decisions are logged. These assisted arrivals are training data, never counted as unassisted CNN passes.
6. The first recovery model still drifted at the traffic-obscured turn. A wider training-only recovery window permits more learner deviation before expert takeover. Larger steering disagreements receive extra sampling weight. Failed learner episodes can contribute their earlier expert-labeled prefix, with the final 40 decisions (four simulated seconds) excluded. Their crash outcomes remain unchanged in metadata. Failed teacher demonstrations remain excluded entirely. This prefix rule has a unit test; no validation episode can enter training through it.
7. Fit the next CNN and evaluate through `neurodrive.simulator.city`, where no ego expert is constructed. Arrival, collision, off-road status, moving traffic, actual applied actions, and both turn instructions are recorded. Failed trials remain in the attempt ledger.

The target is the known `XST` route, map seed 30, in fictional Meridian Quarter. Traffic seed 30 is development data; a successful run on it demonstrates adaptation to that configuration, not unseen-traffic or unseen-city generalization. Initial independently seeded traffic often collided even under the teacher. Reserved seeds 1051–1053 are not a reported generalization result unless their actual trial reports exist.

## Reproduce

Use the existing pinned MetaDrive and Torch environments. Run from the repository root; graphical access is required. Every collection and evaluation command requires a fresh output directory.

```sh
.venv-ml/bin/python -m neurodrive.models.train_city \
  --data data/city-learning/v4 --output results/city-learning/my-model \
  --epochs 60 --control-mode target-speed --recovery-boost 12 \
  --init results/city-learning/model-v3/best.pt

.venv-ml/bin/python -m neurodrive.simulator.city \
  --controller city-cnn --checkpoint results/city-learning/model-v4/epoch-40.pt \
  --traffic-seed 30 --light-traffic \
  --output results/city-learning/my-traffic-run
```

The frozen city candidate is `model-v4/epoch-40.pt`, selected after an unassisted development traffic arrival. Its first successful light-traffic run covered 206.9 m in 45.3 simulated seconds, exercised left and right instructions, and observed ten moving NPCs, with no collision or off-road event. The CNN requested braking on 27 decisions. Subsequent verification uses the exact same checkpoint hash; the report records those outcomes separately. Selection uses the known development configuration and is not a held-out traffic result.

Fresh verification passed: empty city arrived in 43.7 simulated seconds; repeated light traffic arrived in 45.5 seconds over 206.0 m with ten moving NPCs and 26 braking decisions. Both exercised left and right instructions, with no collision or off-road event. The successful checkpoint SHA256 is `ef7d0225c6f5a37ae32dc30564ba318366c7009b52c7be884063fa75571d89ff`. The suite passed 174 tests, and the audit verified 673 prior files unchanged. Sixteen unassisted driving attempts, including failures, remain in the report.

The simulator uses its native destination-arrival criterion, which reports roughly 98% route completion at the destination boundary. Do not reinterpret that fraction as a failed arrival. Videos are actual simulator rendering at 2× simulation time with a two-second final hold. The city has unsignalized intersections and no pedestrians; its buildings are visual scenery without collision bodies.

See `results/city-learning/index.html` and `summary.json` for the latest measured unassisted outcomes and the complete attempt ledger. Checkpoint source snapshots are stored with model versions to retain the code used for training.
