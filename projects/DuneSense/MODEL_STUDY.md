# DuneSense model study

See the [CNN and MLP architecture comparison](ARCHITECTURE_STUDY.md)
for the latest experiment, its validation criteria and the selected models.

## Optimized virtual survey

Launch **Start-Optimized-Survey.cmd**, choose **Start survey** and press **F** during the route to set the simulated charge to 21%. The forecast can then direct the rover back to base. This version runs both saved models in the 2D survey, caching predictions for repeated inputs. The earlier launchers and the independent 3D villa are unchanged.

[Results chart](outputs/optimization/virtual/results.png) · [Survey preview](outputs/charts/optimized_survey.png) · [Metrics](outputs/optimization/virtual/metrics.json) · [Controllers](outputs/optimization/virtual/controllers.csv) · [200 runs](outputs/optimization/virtual/episodes.csv)

### CNN for terrain classification

The [optimized CNN](outputs/optimization/virtual/terrain.keras) combines mean and maximum activations from all three convolutional blocks. Its 224 features feed dense layers of 96 and 48 units and a three-class output. The convolutional filters stayed fixed while the classifier learned from JPL, Hainan and INSA samples. The [validation log](outputs/optimization/virtual/terrain_validation.json) records every epoch. Epoch 43 balanced JPL macro F1 and sand recall with field and lab accuracy. The decision combines 40% of the central patch score with 60% of the surrounding scores. The sand weight is two when rocky ground leads.

| Previously evaluated benchmark | Previous adapted CNN | Optimized CNN |
|---|---:|---:|
| JPL accuracy, 8,914 patches | 88.87% | 90.85% |
| JPL macro F1 | 0.829 | 0.855 |
| JPL sand recall | 75.59% | 81.69% |
| JPL sand precision | 75.72% | 75.55% |
| Hainan accuracy, 864 patches | 63.31% | 82.99% |
| INSA accuracy, 96 patches | 100.00% | 95.83% |

The optimized CNN detected 482 of 590 JPL sand patches, up from 446. It missed four lab sand patches. The Hainan sample covers 24 original source identifiers and the lab sample contains four photos. Crops from a single image are related. These comparisons used existing evaluation sets, with model selection confined to validation splits.

### MLP for the robot battery

The [robot MLP](outputs/optimization/virtual/updates.keras) uses nine features per pack, including elapsed time since the latest charge update, recent current, previous drops and pack identity. It predicts the number of downward updates over five minutes in four classes, from zero through three or more. A decoder maps the median class to this battery system's reported charge steps and averages the two pack estimates. The decoder treats three or more updates as three. This experiment uses the robot records only. The separate vehicle MLP is excluded.

Training used the first 80% of routine A. Its final 20% selected [epoch 28 and the median decoder](outputs/optimization/virtual/battery_validation.json). On the same [50 forecasts from routine B](outputs/optimization/virtual/charge_step_300s.csv), mean absolute error fell from 0.116 to 0.088 percentage points. Across seven forecasts starting at 20% or less, it fell from 0.244 to 0.171. Larger errors remain a trade-off. Root mean square error rose from 0.222 to 0.243. At 9.2% charge, the optimized forecast was 6.8% while the recorded outcome was 5.6%.

### Virtual robot behavior

The survey assigns recorded photographs to map tiles and matches battery histories by charge. The virtual scene and electrical load are simulated separately. Sensor rules, path steering and the return threshold are shared across applicable controllers. The measured reserve stays at 20% and the forecast alert is 20.25%.

Each of four controllers completed 10 normal routes, returned early in 20 cases and stopped protectively in 20 cases. No collisions occurred. Compared with sensors alone, both models together lowered mean peak current from 2.824 to 2.509 A. Normal trips took 29.27 versus 25.14 seconds and consumed 0.1145 versus 0.1119 Wh. Better model scores did not increase mission completion.

### Reproduce the virtual survey

After preparing the data, full image grids and earlier candidates described below, run these commands from the DuneSense directory.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m models.virtual_terrain
& $python -E -s -B -m models.virtual_battery
& $python -E -s -B -m analytics.virtual_study
& $python -E -s -B -m analytics.plot_virtual
& $python -E -s -B -m demo.simulator --optimized --snapshot
& $python -E -s -B -m pytest -q -p no:cacheprovider tests
```

## Training with additional real data

[Results chart](outputs/optimization/adaptation/results.png) · [CNN metrics](outputs/optimization/adaptation/terrain.json) · [Image splits](outputs/optimization/adaptation/sources.csv) · [MLP metrics](outputs/optimization/adaptation/battery.json) · [Held-out forecasts](outputs/optimization/adaptation/trips.csv)

### Terrain CNN

I retained the convolutional layers of the optimized CNN and trained the final dense layers on real JPL, INSA and Hainan data. Each training batch sampled 80 JPL patches, 32 field patches and 16 laboratory patches. Both CNN versions use the same mirrored views and neighboring patch rule. The new weights are in [terrain_multi.keras](outputs/optimization/adaptation/terrain_multi.keras).

The new field sample comes from [Boqun Li's Hainan University dataset](https://doi.org/10.5281/zenodo.20404766). Six contiguous sections of the archive supplied 48 sand and 48 loam crops per split. Loam maps to the soil class. The 288 crops came from 106 distinct source identifiers with no identifier shared across splits. Test results cover nine cells per crop across 24 source identifiers. Nearby cells and crops can be correlated. The small archive sample does not represent the full dataset.

For [INSA Lyon](https://doi.org/10.5281/zenodo.13322242), photos 3–5 of each material supplied training examples, number 6 supplied validation, and 1–2 remained evaluation examples. They show similar material arrangements and some nearly identical views. The JPL and INSA test photos were previously scored. The Hainan test crops are new to this experiment.

Selection gave half the weight to JPL validation macro F1, 30% to average class recall on the field sample and 20% to average class recall in the lab. Only checkpoints within 0.02 of the baseline JPL validation macro F1 or higher were eligible. Epoch 30 was selected. The table reports patch accuracy.

| Test set | Previous CNN with neighbors | Adapted CNN |
|---|---:|---:|
| Hainan field, 864 patches | 41.90% | 63.31% |
| INSA lab, 96 patches from four photos | 45.83% | 100.00% |
| JPL yard, 8,914 patches | 89.26% | 88.87% |

The new CNN recognized 282 of 432 field sand patches and 265 of 432 loam patches. The previous version recognized zero sand patches and 362 loam patches. In the lab the new version recognized all 48 sand and 48 gravel patches. On JPL the proportion of predicted sand patches that were correct rose from 71.4% to 75.7%, but sand recall fell from 82.5% to 75.6%. The candidate missed 41 additional sand patches there. JPL macro F1 declined from 0.838 to 0.829. The simulator defaults are unchanged.

### Battery MLP

The [60 Ah candidate](outputs/optimization/adaptation/vehicle_60ah.keras) is specific to the BMW i3 driving records. The two-pack robot retains its existing 17 Ah per-pack model. Current divided by nominal capacity expresses discharge rate in units of C. The model uses this rate, recent charge loss, idle and regenerative behavior, and trailing statistics. Two hidden layers have 24 and 12 ReLU units. Training used Huber loss and five minutes of history per example.

The 64 eligible trips were shuffled with seed 42 and split into five groups. Each iteration used three groups for fitting, one for epoch selection and one for scoring. Windows were spaced 30 seconds apart in training and 300 seconds apart during validation and testing. Each trip was evaluated exactly once, with no records from that trip in that fold's training or validation set. These vehicle records had previously been used in the transfer study. This measures performance on held-out trips from the same vehicle dataset. It does not establish performance on a new vehicle or robot.

| Method | Mean absolute error across 247 forecasts (pp) | Equal weight per trip (pp) |
|---|---:|---:|
| Robot MLP with vehicle current | 2.373 | 2.299 |
| Robot MLP with capacity-scaled current | 2.031 | 2.148 |
| Repeat recent trend | 1.695 | 1.820 |
| Adapted vehicle MLP | 1.573 | 1.591 |

The vehicle MLP beat the trend rule on 41 of 64 trips. It caught one of two crossings of the 20% reserve and generated no early alerts on the evaluation grid. On TripB28, the battery reached 20% while the model predicted 22.03%. This is insufficient evidence for autonomous docking. The saved candidate was refitted for 16 epochs on the eligible trips, the median selected training duration. All reported scores came from held-out folds before that refit.

### Reproducing adaptation

Run after the independent checks below, using the same course environment. The first two commands download development images and field crops. The others write to `outputs/optimization/adaptation`.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m fetch_transfer --development
& $python -E -s -B -m fetch_field
& $python -E -s -B -m models.adapt_terrain
& $python -E -s -B -m models.adapt_battery
& $python -E -s -B -m analytics.plot_adaptation
```

## Independent data checks

[Comparison chart](outputs/optimization/context/transfer.png) · [JPL predictions](outputs/optimization/context/test.csv) · [Lab photos and counts](outputs/optimization/context/insa.json) · [Vehicle forecasts](outputs/optimization/context/vehicle.csv)

### Using more of the camera image

The CNN still takes a 32 × 32 RGB crop. The new offline decision combines its scores with those of adjacent crops from the same photo. It uses every position in a regular grid, including regions excluded by the reference mask. The labels are used only for scoring and validation. This requires access to a larger image. The current simulator continues to use single patches.

The 100 JPL validation photos selected 40% weight for the center and 60% for the mean of its available neighbors within two grid positions. When rocky ground wins, double the sand score for the label decision. The search maximized sand precision while preserving validation recall, macro F1 and accuracy against the earlier calibrated settings. All settings were frozen before the following tests.

| JPL, 100 previously evaluated test photos | Calibrated single crop | With neighbors |
|---|---:|---:|
| Sand precision | 63.1% | 71.4% |
| Sand recall | 84.1% | 82.5% |
| Sand F1 | 0.721 | 0.766 |
| False sand labels | 290 | 195 |
| Missed sand patches | 94 | 103 |
| Overall accuracy | 87.37% | 89.26% |
| Macro F1 | 0.808 | 0.838 |

The 95% paired bootstrap interval for the change in macro F1 was +0.017 to +0.044, using 2,000 resamples of entire photographs. Test recall declined despite the validation constraint. Nearby predictions can obscure small areas of sand.

### Lab photos from INSA Lyon

The [INSA soil image dataset](https://doi.org/10.5281/zenodo.13322242) provides an independent camera and lighting setup. The check uses Hostun sand and gravel photos numbered 1 and 2 in the RGB archive. It excludes mixed samples and synthetic sand. Each photo supplies a central 384 × 256 region divided into 24 non-overlapping 64 × 64 crops. Gravel maps to the broad rocky class. There is no soil reference in this small check. The four photos are the sampling units and may show repeated views of the same material.

Both versions classified **all 48 sand patches as soil**. The contextual decision identified 44 of 48 gravel patches as rocky, compared with 36 previously. The two gravel photographs look nearly identical. This check exposes a failure under different imaging conditions and cannot estimate performance across outdoor locations. No INSA examples were used to change the settings.

### Single-pack transfer to a different vehicle

The [BMW i3 driving-cycle data](https://www.kaggle.com/datasets/atechnohazard/battery-and-heating-data-in-real-driving-cycles) provide a test of the shared MLP on one battery at a time. There are no paired robot packs in these records. The two [RoboBATT](https://doi.org/10.5281/zenodo.21853137) releases contain the same underlying battery runs. Independent validation of the two-pack robot still requires new discharge records.

The analysis used the time, battery current and reported SoC columns, reversed current polarity to make discharge positive and preserved 10 Hz timing. Each forecast consumed five minutes of history. Future intervals were disjoint within each trip. Ten windows with gaps, missing data, invalid readings or charge jumps over one point per 0.1 second were rejected. Across 70 trip files, 64 supplied 247 usable forecasts. The MLP weights were frozen. A separate sensitivity check scaled current features by 17/60 to account for nominal pack capacities. The robot-specific adjustment below 10% was omitted.

| Five-minute forecast | Mean absolute error, percentage points | Missed crossings out of two |
|---|---:|---:|
| Repeat last five-minute trend | 1.695 | 1 |
| Subtract two percentage points | 1.816 | 2 |
| MLP with scaled current | 2.031 | 2 |
| MLP with measured current | 2.373 | 2 |
| Repeat current charge | 3.081 | 2 |

Every method used a 20.25% alert threshold against an actual 20% reserve. The trend rule also generated one early warning. Only one usable forecast began at or below 20%. The shared MLP transferred poorly to this platform. Use the measured charge as a separate safeguard in simulation and collect target-platform logs before considering physical control.

### Reproduce these checks

Start with the existing calibrated models and JPL archives. The first command downloads four lab photos. The second downloads the public vehicle ZIP. The grid preparation command uses the full RGB archive, and the selection command writes validation settings before scoring test labels.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m fetch_transfer
if (!(Test-Path data/raw/bmw_trips.zip)) {
    curl.exe -q -fsSL "https://www.kaggle.com/api/v1/datasets/download/atechnohazard/battery-and-heating-data-in-real-driving-cycles" -o data/raw/bmw_trips.zip
}
& $python -E -s -B -m models.context
& $python -E -s -B -m analytics.context_study
& $python -E -s -B -m analytics.vehicle_transfer
& $python -E -s -B -m analytics.soil_transfer
& $python -E -s -B -m analytics.plot_transfer
```

## Follow-up experiment on sand and low charge

Run **Start-Calibrated-Survey.cmd** for the optional 2D survey. Press **F** during a survey to set simulated charge to 21% and test a forecast-triggered return. The normal launcher and 3D villa are unchanged. Both candidate networks keep their trained weights. This experiment changes how their predictions are used.

[Comparison chart](outputs/optimization/calibration/comparison.png) · [Validation settings](outputs/optimization/calibration/settings.json) · [Benchmark report](outputs/optimization/calibration/report.json) · [Simulation results](outputs/optimization/calibration/controllers.csv)

| Existing benchmark | Previous candidate | Calibrated |
|---|---:|---:|
| Sand correctly identified out of 590 patches | 438 | 496 |
| Sand recall | 74.2% | 84.1% |
| Sand precision | 72.9% | 63.1% |
| False sand labels | 163 | 290 |
| Rocky ground recall | 78.1% | 74.6% |
| Overall accuracy | 87.48% | 87.37% |
| Macro F1 | 0.813 | 0.808 |
| Five-minute charge MAE, 50 forecasts | 0.153 pp | 0.116 pp |
| Starting charge at or below 20%, seven forecasts | 0.506 pp | 0.244 pp |

**CNN.** Validation selected the highest macro F1 that preserved the original model's validation sand recall, accuracy and macro F1. Average the CNN outputs for each crop and its horizontal reflection. If rocky ground wins, multiply the sand score by 3.5 for label selection only. The controller sees the unweighted score for the chosen label, so a disputed sand label invokes the uncertain-terrain speed limit. The additional inference costs processing time. Compared with the previous candidate, the 95% photo bootstrap interval for the macro F1 change spans −0.022 to +0.010. Use this option when missing sand matters more than false sand alarms.

**MLP.** In routine A, the charge readings for each pack dropped in larger steps near empty. Validation selected a factor of two for the portion of predicted loss below 10% per pack. Clip each resulting charge to 0–100% before averaging. This adjustment is specific to the observed battery management system. It changed only three of the seven low-charge forecasts on routine B. The last forecast became less accurate, predicting 1.69% against a reported 2.80%. The charge errors above are in percentage points (pp).

**Docking.** The measured reserve stays at 20%. A separate forecast threshold of 20.25% eliminated seven missed alerts on overlapping windows around one validation crossing. On routine B, both versions caught the sole crossing on the five-minute grid. Checking every ten seconds produced two early alerts with the margin versus one without it. These overlapping windows describe the same discharge. Independent discharge runs are needed before using this rule on hardware.

**Simulation.** All four controllers again completed the ten normal routes, returned in twenty cases and stopped protectively in twenty cases each. Across 200 runs there were zero collisions. With both calibrated models, mean peak current was 2.515 A, compared with 2.824 A for sensors alone. Normal journeys took 29.23 seconds versus 25.14 seconds and consumed 0.1144 Wh versus 0.1119 Wh. The earlier study below documents the unadjusted candidates.

## Terrain recognition

The original CNN was fine-tuned with a smaller learning rate, cosine decay and a batch size of 96. Sampling in proportion to the square root of each class count reduced the amount of repeated sand data. We selected epoch 2 by validation macro F1, including the original weights as epoch 0. Photographs stayed in their assigned partitions. Horizontal flips were confined to training.

| JPL test set, 100 photos and 8,914 patches | Original | Candidate |
|---|---:|---:|
| Accuracy | 86.40% | 87.48% |
| Macro F1 | 0.788 | 0.813 |
| Sand precision | 60.0% | 72.9% |
| Sand recall | 79.7% | 74.2% |
| Rocky ground recall | 70.5% | 78.1% |
| Macro F1 outside the pilot photos | 0.785 | 0.808 |

Of 590 sand patches, the candidate recognized 438 and the original recognized 470. The candidate confused 115 sand patches with rocky ground, up from 83. Both missed the same number of sand patches as soil (37). The change matters for the rover because each label has a different speed limit.

A paired bootstrap resampled complete photos 2,000 times. The 95% interval for the macro F1 difference was +0.003 to +0.047. Similar photos from one facility may still be correlated. These scores only describe this Mars Yard benchmark. Local outdoor and indoor performance require separate photos and labels.

## Five-minute battery forecasting

The robot reports charge in discrete steps. The two battery packs update at different times. A shared MLP predicts five-minute charge loss separately for each pack, clips the resulting charge estimates to 0–100% and averages them. Its inputs differ from the original aggregate MLP. Use `models.optimize_battery.forecast` for the candidate.

For each pack the inputs are time since the last observed charge change, accumulated ampere-seconds since that change, size of the last step, preceding five-minute drop, 60-second and 300-second mean currents, 300-second current standard deviation and fractional charge. All are computed from the last five minutes. A change outside the window is treated as unobserved.

The first 80% of routine A supplied training data. The last 20% supplied validation data. Each partition was windowed independently. We selected epoch 15 by validation mean absolute error (MAE). Evaluation on routine B used the same 50 five-minute forecast origins for every method. The values below are percentage points of reported charge.

| Method | MAE | RMSE | MAE at starting charge ≤20% |
|---|---:|---:|---:|
| Original MLP | 0.316 | 0.421 | 0.629 |
| Median training drop | 0.256 | 0.421 | 0.543 |
| Per-pack MLP | 0.153 | 0.307 | 0.506 |

Low charge remains a concern. The candidate missed the 20% reserve boundary in seven overlapping validation windows on routine A. On the routine B grid, only one forecast crossed that boundary and seven forecasts began at or below it. The worst low-charge overestimate was 1.59 points. New discharge runs are needed to test this behaviour, especially near docking. The model forecasts the reported charge of this platform. It cannot diagnose motor faults or estimate remaining battery life.

## Four-controller comparison

The replay reused predictions from the frozen models. It read only predicted classes, confidence, starting charge and forecasts. The four policies shared the same route and sensor rules. Each single-model controller ignored the other model's output. Motion and battery use were simulated. Recorded terrain patches were assigned to map tiles and battery histories were matched by charge. These inputs are independent of the simulated surface and electrical load.

| Controller | Mean peak current, all cases (A) | Normal trip time (s) | Normal trip energy (Wh) |
|---|---:|---:|---:|
| Sensors | 2.824 | 25.14 | 0.1119 |
| Sensors and CNN | 2.620 | 29.32 | 0.1145 |
| Sensors and MLP | 2.661 | 25.14 | 0.1119 |
| Sensors and both models | 2.456 | 29.32 | 0.1145 |

Each controller completed 10 normal routes, returned early in 20 low-charge or reserve cases and stopped protectively in 20 obstacle or motor cases. No collisions occurred. The combined controller reduced mean peak current by 13.0% relative to sensors alone. Normal journeys took 4.19 seconds longer and used about 2.3% more energy. Energy is an estimate from simulated terminal power at each control step. This experiment measured the 2D survey. The independent 3D villa uses its own navigation logic.

## Reproduce from the DuneSense directory

Use the course environment, the original saved models and the existing datasets. The commands write to `outputs/optimization`. To repeat only the simulation, run the fourth command after generating the comparison files.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m models.optimize_terrain
& $python -E -s -B -m models.optimize_battery
& $python -E -s -B -m analytics.compare_models
& $python -E -s -B -m controller.ablation
& $python -E -s -B -m analytics.plot_optimization
& $python -E -s -B -m models.calibrate
& $python -E -s -B -m analytics.check_calibration
& $python -E -s -B -m analytics.plot_calibration
& $python -E -s -B -m demo.simulator --calibrated --snapshot
& $python -E -s -B -m pytest -q -p no:cacheprovider tests
```

The test photos and routine B were previously evaluated in the project. Candidate selection used validation only. Repeating these measurements checks reproducibility. Independent field data are necessary before relying on the estimates for hardware.

Sources include the [JPL Mars Yard dataset](https://data.caltech.edu/records/4vx4w-j7627) and [RoboBATT](https://doi.org/10.5281/zenodo.21853137). See [per-patch predictions](outputs/optimization/terrain_predictions.csv), [battery forecasts](outputs/optimization/battery_predictions.csv) and [all controller episodes](outputs/optimization/controller_episodes.csv).
