# DuneSense transfer and runtime checks

## Phase 2E protocol

Run from the repository root after the Phase 2D setup. Recreate the earlier train and test regions with the current regions2d.py so their metadata includes SHA-256 fingerprints of the source image bytes. Use the [COCO-Stuff 10K mirror](https://huggingface.co/datasets/GATE-engine/COCOStuff10K/tree/main/data) for three additional shards.

| Save under data/raw | Mirror file | Role |
|---|---|---|
| coco-fit.parquet | train-00001-of-00009-85bc178f1327891a.parquet | Additional training |
| coco-cal.parquet | train-00002-of-00009-2f7de650e33152ee.parquet | Selection and calibration |
| coco-blind.parquet | train-00008-of-00009-656da32e9d21394c.parquet | Reserved comparison |

Run python regions2d.py once per argument (train, test, fit, cal and blind). Run python phase2e.py with the Phase 2D base, feature cache and mixed head present. Stop the server before regenerating weights. Start python casa_autonoma/mobile_server.py --calibrated --open to use the candidate. Without --calibrated the existing mixed head stays in place. The local service checks the head against the report fingerprint.

The encoder is frozen. Selection compares 27 three-class ridge heads using three penalties, three source weights and three scales for the last MobileNetV2 block. All patches from a calibration-shard photo go to the same partition by image hash. One partition selects by squared error, the other fits a single softmax scale by log loss. Weights and scale are saved before computing predictions on the reserved shard. The prior COCO test is excluded from fitting. The two models are scored on all reserved examples, including uncertain predictions. Repeated source files and exact crop matches with the reserved COCO data cause the check to fail. Similar scenes, recompressed images and shared buildings can still occur.

Brier score sums squared errors across all three probabilities, averaged over photos. Calibration error uses ten fixed top-confidence bins. Lower is better for both. The offline 85% confidence filter reports counts as well as correct predictions. It is separate from the simulator's additional novelty check. This threshold is a policy choice, not an accuracy guarantee.

These are labeled square regions inside real scenes, not a verified new-building trial. A scene can supply multiple materials. Scenes may include exterior surfaces. The rover sees a rendered camera patch without segmentation masks. The villa stress test has no wood ground truth. Keep the three-class mode experimental until independent buildings and unfamiliar simulated finishes both support promotion.

### Results on the reserved set

The original indoor archive contributed 1,537 training images. Two COCO training shards supplied 202 patches. Selection used 40 examples and calibration used 62. The fixed comparison used 100 patches from 93 separate source files. On these patches Phase 2D scored 83/100 and Phase 2E scored 78/100. The latter scored 170/175 on the earlier indoor archive. The new candidate therefore remains optional. Temperature scaling reduced Brier score from 0.468 to 0.303 and calibration error from 0.301 to 0.105 on these new patches. At 85% confidence only 38 predictions were accepted and 36 were right. This is 38% coverage, not 95% overall accuracy. The [results](phase2d-results/phase2e.json) include confusion matrices.

## Phase 2F battery forecast

The original residual-44 plus standard-43 decoder remains available with battery=legacy. The standard-43-only power-5 version remains available with battery=sharp. The villa now uses a balanced blend by default. A least-squares fit on routine A validation gave the sharp forecast a weight of 0.12235121. This is a weighted average of two predictions from the same two networks. It estimates five-minute charge, not physical battery degradation.

| Check | Prior MAE | Balanced MAE | Prior RMSE | Balanced RMSE |
|---|---:|---:|---:|---:|
| A chronological validation | 0.08672 | 0.08553 | 0.21396 | 0.21386 |
| B, 50 forecasts | 0.06779 | 0.06562 | 0.13633 | 0.13557 |
| B, shifted 150 seconds | 0.06843 | 0.06466 | 0.14310 | 0.13913 |

Errors are percentage points. The shifted run overlaps the original trace. Both had only one reserve crossing. We compared 3,731 probability combinations and 1,680 multi-network configurations. Their validation winners regressed on routine B. The fixed midpoint also raised routine B RMSE. These experiments informed the blend design, so B is a regression check, not an independent estimate of future performance. All 50 browser forecasts are checked against Keras reference values. See [blend](phase2d-results/blend.json), [decoder grid](phase2d-results/phase2f.json), [ensemble](phase2d-results/ensemble.json) and [midpoint](phase2d-results/midpoint.json).

Training scripts phase2f.py and ensemble2f.py require the academic checkout, original checkpoints and [RoboBATT](https://zenodo.org/records/21853137). For a new recording, run python validate_trace.py file.csv there. It requires the same two-pack BMS conventions, currents and charge fields, and at least 6,001 consecutive 10 Hz samples with nanosecond timestamps. It rejects overlapping timestamps with known traces. Check provenance separately. No new compatible independent recording was available. Car trips cannot validate this dual-pack robot decoder.

## Phase 2G rendering

Static opaque room meshes are split into three-metre cells so camera frustum culling can skip distant rooms. Fixed geometry retains its transforms. In asynchronous modes the controller continues stepping while inference is pending, and the frame counter now counts draws. Sensor dimensions and geometry are unchanged.

Run the calibrated service from the root, then from casa_autonoma run these commands with Node, Playwright and Chrome installed.

~~~text
node tests.cjs
node neural-tests.cjs
node mobile-tests.cjs
node mission2g.cjs multi-classic multi live
node stress2e.cjs
node smoke-mobile.cjs
~~~

| Water delivery | Draws/s | Elapsed seconds | Successful responses |
|---|---:|---:|---:|
| Calibrated, original batching | 1.35 | 91.52 | 24 |
| Calibrated, cell batching | 1.88 | 65.56 | 29 |
| Binary live, cell batching | 1.95 | 64.74 | 33 |

One Chrome SwiftShader run per condition at 720 × 460 in Eco mode, with director tracking, the same battery decoder and the same water request. All three delivered to Lorenzo without a recorded collision, failed mission or offline signal. The classic query flag disables cell batching only. The observed difference is not a guaranteed speedup. Software rendering remained slow. Hardware GPU and real-time performance are unverified.

The [512-view stress test](phase2d-results/stress2e.json) counted every raw prediction. Original finishes scored 241/256 (94.1%) and alternate finishes 133/256 (52.0%). The 85% confidence threshold alone admitted 178 views, 141 correct. Combined with the older novelty guard it admitted just one of 512. The candidate would almost always report unknown and use the speed cap. Delivery success does not establish usable vision. The legacy guard was fitted to real photos and needs separate validation on rendered inputs before any change to the default.
