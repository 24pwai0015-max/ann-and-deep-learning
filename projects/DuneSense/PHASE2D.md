# Phase 2D | How well does floor recognition transfer?

The research mode distinguishes carpet, tile and wood. It uses a frozen MobileNetV2 with pooled means and standard deviations from four blocks and a three-output ridge classifier. It always limits speed to 0.70 m/s or less. The older two-class novelty check can flag wood too. A question mark means a tentative prediction on an unfamiliar frame. Scores are margins, not probabilities. The live default stays binary.

| Evaluation | Indoor training only | Mixed training |
|---|---:|---:|
| Indoor archive test | 175/175 (100%) | 172/175 (98.3%) |
| COCO-Stuff test areas | 73/109 (67.0%) | 74/109 (67.9%) |

The 95% goal for unseen real floors remains open. The indoor archive has no verified building split. Exact resized RGB duplicates were removed in train, validation, test order. Counts were 1,537, 166 and 175. The indoor head selected a penalty of 0.01 by validation mean squared error. A separate five-fold check with a fixed penalty of 0.1 kept 60 appearance clusters together and scored 1,771/1,878 (94.3%). These clusters can still share locations. The indoor head classified all 40 prior industrial close-ups as carpet.

COCO-Stuff uses human segmentation masks to isolate one square per material per scene (minimum 33 pixels wide). Labels 101, 117 and 118 correspond to carpet, floor-tile and floor-wood. Images can include outdoor settings. The masks supply crop locations only. This measures patch classification, not automatic localization. After seeing the first external result we trained another head with equal total weight per source and fixed penalty 0.1, adding 30 carpet, 30 tile and 31 wood patches from a separate training shard. No exact train/test crop overlaps were found. The reused external set is exploratory. The mixed head recognized 22/29 carpet, 20/40 tile and 32/40 wood patches. Reserve whole buildings from new sources before any further model selection.

## Run the research mode

Use Python 3.12 with TensorFlow 2.20, compatible NumPy, Pillow, opencv-python and pyarrow 19.0.1. From the project root, if the binary base is absent, run `python rebuild2d.py` to reconstruct it from the original cached descriptors and Keras ImageNet weights. The first run can download the backbone. Run `python casa_autonoma/mobile_server.py` and open http://127.0.0.1:8767/index.html?cnn=multi&battery=sharp&film=1#delivery . Press 4 for director tracking or 1 for follow. Without the local service, open casa_autonoma/delivery.html for the compact simulator.

## Reproduce training

Use a fresh output folder for each dataset revision. The scripts reuse features.npz when present. Stop the server before rebuilding weights.

1. Put [IndoorSurfaceDataset](https://zenodo.org/records/8415260) in outputs/advanced/indoor-full.zip with IndoorSurfaceDataset/train, validation and test folders.
2. From [COCO-Stuff 10K](https://huggingface.co/datasets/GATE-engine/COCOStuff10K/tree/main/data) save train-00000-of-00009-12c94c76aa265062.parquet and test-00000-of-00001-a79acf1545229e7a.parquet as data/raw/coco-train.parquet and data/raw/coco-test.parquet. See the [label map](https://github.com/nightrome/cocostuff/blob/master/labels.txt).
3. Run `python regions2d.py train`, `python regions2d.py test`, `python phase2d.py` and `python mixed2d.py` in sequence. Restart the server to load mixed.npz. Matrix rows are truth and columns are predictions in carpet, tile, wood order.

## Battery trade-off

The default averages residual-44 and standard-43 probabilities and squares before normalization. The optional battery=sharp decoder uses standard-43 alone with exponent 5, selected from 357 weight/exponent settings on the chronological validation tail of RoboBATT A. This changes decoding of existing MLP outputs. No additional independent battery trace was available. On 50 previously evaluated routine B windows, average error fell from 0.0678 to 0.0557 percentage points and low-charge error from 0.0647 to 0.0524. RMSE rose from 0.1363 to 0.1480. Both detected the single reserve crossing. These are charge forecasts using replayed inputs, not estimates of long-term battery health.

## Tests

From casa_autonoma run `node tests.cjs` and `node neural-tests.cjs`. For the browser tests install Playwright and Chrome, run the local service, then run `node mission2d.cjs live multi` and `node stress2d.cjs`. The mission test checks successful delivery, collisions, director mode, inference endpoint and fallback. The stress test uses 512 rendered carpet and tile poses, with no wood ground truth.

## Recorded browser checks

Chrome with SwiftShader at 720 x 460, Eco, director tracking, one water request per mode. All three runs delivered to Lorenzo, with no recorded contacts, failures or offline signal. Live averaged 1.97 draws/s, the previous adaptive model 1.95, and mixed with the sharp MLP 2.10. These are software-rendered draw rates under local load, not GPU benchmarks. A first run timed out during multiclass inference. The server now warms the graph before accepting requests. A request may still be in flight when the browser closes.

The API contract test (python check_api2d.py with the original archive) rejected a malformed frame and a foreign origin, then correctly classified one example of each material. Battery replay parity checks use fixed Keras references. Tests cover a single device and limited scenarios. See phase2d-results for the measurements.

On 512 rendered poses the mixed model got 230/256 original finishes and 136/256 alternate finishes correct (366/512 overall). The counts by style-light combination are in phase2d-results/stress.txt. Each group includes 32 carpet and 32 tile targets. No uncertain predictions were removed.
