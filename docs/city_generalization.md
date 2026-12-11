# City and traffic generalization

The report and diagnostic paths below are relative to the repository root after [restoring the research artifacts](github-artifacts.md).

**There is no qualified release.** The strongest completed candidate, Independent7 selected epoch 38, completed 12 of the then-13 development cases, then collided in the original known-route regression. Pixel10 final completed five required cases, but collided on two additional traffic checks. Both Continuous11 snapshots also collided on the regression. FullPixel12 trained both visual encoders and all three continuous traffic heads for 22.2 minutes; both saved candidates then collided on the first required drive. No training job is currently active. The suite now requires **15 development arrivals on one checkpoint**, followed by three untouched final cases. Live measurements and actual CNN recordings appear on the experiment page (`results/city-learning/generalization-v1/progress.html`). Assisted references never count as autonomous CNN passes.

## Evaluation

The development suite contains five Meridian traffic seeds (1051–1053, 9911 and 9913), Canal, Market, Junction, opened layouts 61–63 and 71–73, and the original known-city traffic regression. Every case must arrive natively with actual moving NPCs, no collision or road departure, no ego expert, and no emergency override. The regression runs first and must exercise both left and right instructions. Passing drives from different checkpoints are never combined. The two additional traffic cases became mandatory after Pixel10 failed them; they are no longer described as unseen.

Layouts 81–83 and traffic seeds 4051–4053 remain excluded from every training/validation ancestor. Before their first reset, the final runner freezes checkpoint, plan, source and development-summary hashes. It checks unseen geometry signatures and records all three outcomes without fitting between them. Any declared additional development check must also pass before this suite opens. If the reserved suite fails, all its cases become development and a fresh suite must be declared before further fitting.

Native arrival occurs at the simulator destination boundary, near 98% route progress; this does not test parking. Seeded reruns can follow different trajectories. All claims concern recorded finite simulation trials.

The opt-in valid-start generator repairs only physically touching or penetrating NPC bodies at reset, before the first controller observation. It moves the affected NPC to the nearest free 10-metre slot on the same lane, retaining every NPC, type, speed and normal policy. The ego is unchanged. There is no safety halo or subsequent driving intervention. The original raw layout 63 contained a truck penetrating the ego by 0.1275 metres before any action; zero throttle and full braking both collided at step one. Raw outcomes remain in the reset diagnostic (`results/city-learning/generalization-v1/raw-reset63-audit/audit.json`).

## Learned controller

A Conv1D route CNN predicts steering from planned lane-centre points at 3, 5, 8, 12 and 20 metres in ego coordinates. These use the simulator map and ego pose. Its source fit uses 50,000 synthetic training paths and 10,000 separate validation paths.

The traffic CNN uses synchronized front, left and right camera histories at offsets −2, −1, −0.4, −0.2 and 0 seconds, measured speed, the current turn instruction and causal navigation history. Side cameras face ±60 degrees with 90-degree horizontal fields of view. Separate learned visual encoders serve left versus forward/right instructions; each encoder shares weights across the three views. Forward and left use causal navigation, while right ignores it. No route ID or traffic seed enters inference.

FullPixel12 uses continuous speed/stop heads for forward, left and right instructions. It updates both visual encoders and all three heads, while keeping the route steering CNN fixed. It has no categorical correction gate. The combined controller contains **527,090 parameters**, including 513,393 traffic parameters and 13,697 route parameters. A proportional tracker converts learned desired speed into throttle/brake. A separate stop auxiliary classifier shapes RGB features during fitting and is discarded from the exported driver.

This is map/navigation-aided simulation driving. No NPC state, future input, collision forecast, expert action, geometric steering formula or emergency override enters CNN evaluation. The runtime maximum remains 18 km/h, with light traffic density 0.05. The streets are fictional and unsignalized, with visual buildings and no pedestrians.

## Latest training

FullPixel12 started from Continuous11 selected epoch 6. It uses 39,567 training and 22,319 validation observations across 69 recording sets, including replay; these are overlapping counts, not unique images. Camera histories are streamed from a 4.56 GB uint8 cache. The source targets use complete maneuver-specific controller predictions, with executed assisted corrections overriding replay targets for every maneuver. Both RGB encoders and all heads train for six MPS epochs with visual learning rate 0.00001 and head learning rate 0.00003. Corrected examples receive additional sampling and loss weight. The auxiliary stop classifier uses RGB, speed and turn, with class-balanced loss, and supplies no runtime control.

Selection uses episode-macro and worst-maneuver speed error, correction error, missed stops and false stops. All 592 validation stop targets are scored. The validation-selected snapshot and distinct final epoch 6 are predeclared development candidates. Validation supplies no gradients. Neither training loss nor reference agreement qualifies a controller: all 15 native development drives must pass before final layouts 81–83 open. The older method history below describes rejected fits and is retained for traceability.

Independent7 completed all twelve multi-route/traffic cases, but its known30 regression collided at 43.7 simulated seconds. Its predeclared final80 snapshot also collided in an early extra regression check. One City71 recording was interrupted during evaluator shutdown; its partial trace is retained and does not count as a completed drive.

Independent8 added executed crossing corrections and soft replay of the residual actor. The fit used 37,857 training and 20,770 validation observations across 65 recording sets, including replay. These are overlapping counts, not unique images. Only 28,422 gate parameters trained; every original visual and continuous actor parameter remained unchanged. Eighty epochs, including new RGB feature preparation, took 17.9 seconds. Validation selected the final epoch, leaving one distinct candidate. It failed the first native regression at 40.3 seconds and was rejected.

That validation recording contained only seven stop corrections versus 174 corrections toward 10 km/h. The next fit explicitly scores missed stops as well as mean speed error. New references retain CNN steering at every step; assistance can change only speed. A late 350-decision handover collided and remains excluded. Assistance from the start completed the route; an earlier 200-decision handover and separate validation recordings are also being collected. Reference failure is preserved without removing any mandatory autonomous test.

Independent9 retains the same architecture and frozen source perception/continuous heads. Replay uses source7 probabilities on prior observations and source8 probabilities on the newly collected source8 observations. This assignment exists only in fitting metadata; runtime loads one CNN, with no donor selection, route ID or seed. Executed corrections from the completed8 and new9 references override replay targets. Corrected stops receive a threefold additional loss weight. Selection combines left episode-macro speed error, twice correction error, half the uncorrected replay decision-change rate, and twice the missed-stop rate. These offline objectives cannot qualify a model that stalls or collides: all thirteen autonomous cases still must arrive.

The teacher uses privileged forecasts during collection to choose speed commands. This fit uses its executed commands and frozen CNN probabilities; forecast tensors are not network inputs or runtime control projections. Validation supplies no gradients. Before reuse, feature caches require matching frozen encoders and hashed source/data provenance. All attempted references and driving outcomes remain recorded.

The latest fit used 39,567 training and 22,319 validation observations across 69 recording sets. Eighty CPU gate epochs, including new MPS feature preparation, took 20.4 seconds. The validation-selected epoch21 collided in the known30 regression; the predeclared final epoch80 arrived in 83.5 simulated seconds with ten moving vehicles and both left/right turns, then completed Market. All remaining development cases still require native arrivals on that same checkpoint.

The final snapshot still missed 34 of 38 stop labels on recorded traffic-validation observations. That is reference disagreement on recorded states, rather than a closed-loop outcome count. It is a material limitation and remains visible alongside the native results. Finite route passes do not establish general traffic reliability.

Pixel10 starts from the preserved12/13 source. It updates the left RGB encoder and correction gate; the forward/right RGB encoder, all maneuver-head weights, and route CNN remain fixed. It trains on the same verified69-recording target corpus, streamed from resized uint8 camera caches so the full RGB data need not occupy RAM. Sampled histories matched the original input pipeline within CPU/MPS rounding error. A training-only RGB/speed stop classifier shapes visual features without navigation and will be discarded from the exported controller. The planned12 MPS epochs use a0.00001 visual learning rate and0.00003 gate learning rate, source-prediction replay and executed correction targets. Its selected and distinct final snapshots will face the same native tests; training loss is not a driving result.

The known30 regression runs first from this round onward, followed by the same remaining development cases. Native evaluation uses the ordinary city entry point with no expert, assistance flag, emergency override or changed traffic policy. The original straight/curve benchmark remains separate from this city extension.

## Preserved failures

| Candidate | Measured native result | Disposition |
| --- | --- | --- |
| Retention2 epoch 60 | All ten then-required development cases; next reserved suite 2/3 arrivals, collision on 72 | Rejected; 71–73 became development |
| Independent1 | Eight arrivals, then Canal collision | Rejected |
| Independent2 selected snapshot | Canal arrived, then city 62 collided | Rejected |
| Independent3 restored forward function | Canal collided | Rejected |
| Independent4 selected/final | City 62 collided in both | Rejected |
| Independent5 selected epoch 77 | Four arrivals, then city 72 collided | Rejected |
| Independent5 final epoch 80 | Seven arrivals, then city 71 collided | Rejected |
| Independent6 selected epoch 6 | Six arrivals, then Market collision | Rejected |
| Independent6 final epoch 80 | Three recorded arrivals; additional Market check collided | Rejected |
| Independent7 selected epoch38 | Twelve arrivals, then known30 regression collision | Rejected |
| Independent7 final epoch80 | Market arrived; extra known30 regression collided; City71 interrupted | Rejected |
| Independent8 selected/final epoch 80 | Known30 regression collided at 40.3 s | Rejected |
| Independent9 selected epoch21 | Known30 regression collided at40.9 s | Rejected |
| Independent9 final epoch80 | Regression, Market and71 arrived; city72 collided at101.5 s | Rejected |
| Pixel10 selected epoch 2 | Known30 regression collided at 51.2 s | Rejected |
| Pixel10 final epoch 12 | Five development arrivals; traffic9911 collided at 63.8 s and traffic9913 at 25.0 s | Rejected; both traffic cases added to required suite |
| Continuous11 selected epoch 6 | Known30 regression collided at 39.5 s | Rejected |
| Continuous11 final epoch 80 | Known30 regression collided at 40.7 s | Rejected |
| FullPixel12 selected epoch 1 | Known30 regression collided at 35.5 s | Rejected |
| FullPixel12 final epoch 6 | Known30 regression reached 86.8%, then collided at 89.7 s | Rejected |

FullPixel12 training loss fell from 0.418 to 0.132, while its recorded-validation missed-stop rate increased from 32.6% to 39.9%. The final trace still requested 12.1 km/h at the collision, with a near-zero stop probability. The final image shows a truck adjacent on the left, visible in the left camera. This does not determine collision responsibility or the correct earlier action, but motivates inspecting side-traffic supervision before another fit. No untouched final case was opened.

The earlier final epoch 80 also passed an extra case 72 check. That does not cancel its city 71 failure or qualify Independent7. Every attempt remains recorded. The prior method notes (`results/city-learning/generalization-v1/method-history-before-categorical6.md`) preserve the fuller history, including unsuccessful visual fits, alternate objectives, source timings and former status snapshots.

## Evidence and running a development drive

Current experiment files: training protocol (`results/city-learning/generalization-v1/camera-allpixel12/protocol.json`) and epoch measurements (`results/city-learning/generalization-v1/camera-allpixel12/history.json`). No checkpoint is currently qualified. A final report is generated only after all required development and fresh cases pass, followed by source/data/checkpoint, control and video audits. The command below reproduces a development drive with an older, rejected checkpoint; it is not a qualified demonstration.

From the project checkout, use a new output directory:

```sh
.venv-ml/bin/python -m neurodrive.simulator.city \
  --config config/city-generalization/valid-start-v2/meridian.json \
  --controller city-cnn \
  --checkpoint results/city-learning/generalization-v1/model-dual-independent9-epoch80/best.pt \
  --traffic-seed 30 --light-traffic \
  --output results/city-learning/generalization-v1/my-known30-run
```

Code validation: 298 tests pass, including native/training forward equivalence, gradients through both RGB encoders and all heads, source functions at initialization, executed-intervention target selection, serialized policy loading and rejection of failed or pending extra development checks. Source/target audits recompute replay and assisted targets and verify declared frozen parameters and input contracts. These are implementation checks, not driving evidence. Preservation audits cover 925 prior files. The original report, benchmark, checkpoints and deliverable bundles remain untouched.

Finite simulation results do not establish universal city-driving reliability or real-vehicle performance.
