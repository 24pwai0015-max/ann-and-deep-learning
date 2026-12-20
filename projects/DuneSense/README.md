# DuneSense

An intelligent virtual robot with vision and health awareness  
Artificial Neural Networks & Deep Learning, semester 5  
Muhammad Arsalan (24-PWAI-0015) and Muhammad Aizaz (24-PWAI-0017)

DuneSense combines a camera-based CNN and a telemetry-based MLP to guide a
2D rover in a replay experiment. A rule-based controller uses both predictions and seven range
readings to choose wheel commands.

## Project priorities for instructor review

1. **CNN and MLP quality comes first.** Give both models priority over new
   robot features and visual polish. Use real data, keep final test data
   separate from tuning, and make training and evaluation reproducible.
   Show each model's inputs, architecture, learning curves, predictions,
   errors and effect on a robot decision. Distinguish model predictions
   from scripted behavior, path planning and simulated sensors.
   - **CNN** — Report per-class precision and recall, macro F1, a confusion
     matrix and examples of mistakes. Evaluate household recognition on
     real indoor images before making claims about indoor performance.
   - **MLP** — Compare five-minute charge forecasts against simple rules on
     new, unseen runs. Examine low-charge errors separately. The per-pack
     candidate beat the median rule on routine B, with limited low-charge data.
2. **Visual quality comes second.** Keep the Casa Autonoma concept for the
   3D simulator, with a cinematic Italian villa, warm lighting, marble,
   dark wood and a clear view of the service robot completing its tasks.

## Current status

Open **Start-Architecture-Survey.cmd** to run the Spatial CNN and Residual
MLP selected in the [architecture comparison](ARCHITECTURE_STUDY.md).
Choose **Start survey** and press **F** during the route to demonstrate
the return decision. The comparison covers four CNNs, three MLPs, and
750 virtual runs. The original launchers are still available.

Open **Start-Optimized-Survey.cmd** and click **Start survey** for the
optimized virtual robot. Press **F** during the survey to demonstrate a
forecast-triggered return. The CNN processes real JPL camera crops and their
neighbors. The robot MLP predicts updates to two recorded battery readings.
The [virtual survey study](MODEL_STUDY.md#optimized-virtual-survey) reports
the accuracy, forecast errors and four-controller comparison.

**Start-Calibrated-Survey.cmd** runs the earlier calibrated comparison.
**Start-AI-Survey.cmd** still uses the original models.
The [model study](MODEL_STUDY.md) explains the changes to sand recognition,
low-charge forecasting and docking, along with the four-controller results.

The real-data experiment trains a terrain CNN and a five-minute battery
forecasting MLP on separate datasets. The original seven scene labels and
three health labels in config.py belong to the proposal. The terrain model
uses its own three labels. A standalone simulator supports manual driving and
a scripted survey. The AI survey adds model-based speed limits and return decisions.
The earlier RoboticsHub prototype is untouched.

## Casa Autonoma in 3D

Open **Start-Casa-Autonoma.cmd** to run the offline Three.js villa in your
browser. Choose **Start delivery** for Lorenzo's water request. For a
moving destination, choose **Requests** and **Move recipient to another
room** while the robot is collecting water. Use **Research** for simulated
telemetry and exports. See the [3D guide](casa_autonoma/README.md).

**Start-3D-Delivery.cmd** opens the same villa and assigns water to Lorenzo
automatically. A Spatial CNN fine-tuned on real tile and carpet photographs
reads the live downward-facing virtual camera and limits speed. The Residual
MLP uses RoboBATT replay to guide recharge decisions. A* uses simulated
object coordinates for navigation.
The 2D AI replay remains available for model comparisons.

## Autonomous missions

Open **Start-Missions.cmd** and press **Run** for “Bring me a glass of water”.
The rover drives to the blue glass, collects it and brings it to the purple
**YOU** marker. The green line shows its current plan. The dark line shows
where it has driven. Watch **Replans** as the orange cart crosses its path.

* Select **Add / erase rock** and click ahead of the rover to force a detour.
  Click an added rock to remove it. When a route is sealed the rover waits.
* Choose **Set destination** or **Go to point**, then click open ground.
  You can also type `go to 300, 80` and press Enter. The map is 600 × 400
  with (0, 0) at the top left. Commands use a small set of supported phrases.
* Try **Deliver parcel**, **Find keys**, **Explore** or **Return to base**.
  Search and exploration select nearby unscanned cells on a known map.
  A simulated proximity sensor finds keys within 60 pixels and line of sight.
* Select **Low battery** while carrying water. The rover diverts to the
  charging pad, recharges to 85% and resumes with its cargo. For a faster
  demonstration, click **Speed** to cycle through 1×, 2× and 4×.
* **Motor fault** simulates a stalled drive. **Repair** clears simulated
  faults and restores full charge. **Stop** cancels and drops any cargo.
  **Reset** restores the scene. Space pauses with map focus and Esc stops.

The planner uses A* on a 10-pixel grid with clearance for the rover, a 2.4×
travel cost on high-drag ground and collision-checked shortcuts. It replans
after map edits and when the moving cart threatens the next segment. This
uses simulated positions, virtual pickup and handover, and a known obstacle
map. It does not perform camera-based glass recognition, physical grasping
or mapping of an unknown room.

**Start-AI-Missions.cmd** adds the trained terrain CNN and battery MLP.
Terrain predictions limit speed. A simulated charge or replay forecast at
or below 20% can interrupt a mission for charging. The CNN sees recorded JPL
patches assigned to map tiles. The MLP uses separate RoboBATT recordings
matched by charge level. These predictions illustrate control decisions
and do not measure the virtual terrain or battery directly. Both launchers
keep the webcam off. The original scripted survey remains available.

## Collect real photos for command recognition

[Print the six command cards](Command-Cards.html) on A4 paper, then cut along
the dashed lines. The cards have the same border and ink color so the model
has to learn more than a color cue. Use photographs of the physical cards.
Keep screenshots of the print sheet out of the dataset.

1. Open **Start-Card-Studio.cmd**. It starts with the camera off. Select
   `train`, then select a label. The labels are STOP, GO, IN, OUT, LEFT,
   RIGHT and NO_CARD. For NO_CARD photograph the same surroundings with
   the command card removed.
2. **Camera-free option.** Select **Import … photos from files** for one
   label at a time. Import JPEG or PNG photos from the same recording session,
   then select **Finish import**. The tool copies the center square and
   preserves the original files. Keep the entire card inside that square.
3. **Optional webcam capture.** Only **Start camera** requests webcam
   access. Select the appropriate label and click **Save photo** once per
   view. No frames are saved automatically. **Stop camera** ends the session.
4. Use several sessions for training. Reserve separate sessions for `val`
   (model selection) and `test` (final evaluation). Change lighting, distance,
   background, tilt and the person holding the cards. Keep all photos from
   the same burst in one split even if importing them at different times.
   A starting collection goal is 50 varied training photos and 15 each for
   validation and test per label. More independent sessions improve the test.
5. Check the dataset using the command below. Each split needs all seven
   labels. The checker rejects shared session identifiers, unreadable files
   and identical 64 × 64 inputs. Review near-duplicates manually.

```powershell
& '.\Train-Cards.cmd' --check
```

If the check passes and the collection is ready, double-click **Train-Cards.cmd**.
This runs only the command-card trainer. The simulator and existing terrain and
battery models are unchanged. The trainer never opens a camera. The OpenCV
dependency in `requirements-camera.txt` is only needed for webcam capture.

The studio stores images locally under `data/raw/cards/<split>/<session>/<label>/`.
The loader preserves orientation and avoids horizontal flips. The trainer
uses training-only class weights, validation macro F1 to select the epoch,
then checks model reload and evaluates on held-out photographs. Running
training again replaces the derived Model B files. It leaves raw images alone.

Training produces `outputs/models/cnn_model_b.keras`,
`outputs/metrics/cnn_model_b_report.json`,
`outputs/charts/cnn_model_b_confusion_matrix.png` and
`data/processed/card_manifest.csv`. CPU inference throughput measures single
photo predictions. Live FPS and physical webcam behavior still need a live test.
Command-card predictions are not connected to wheel controls at this stage.

## Try the integrated AI survey

Double-click **Start-AI-Survey.cmd**, allow both models to load, then click
**Start survey**. The dark strip shows the CNN input and prediction, the
MLP's recorded input charge and forecast, and the controller's decision.
Start a new survey for each experiment.

- Press **F** mid-survey to set charge to 21%. The MLP predicts about 19.2%
  for the matching recording. The rover heads home before its own 20% threshold.
- Press **M** while the rover is moving to simulate motor trouble. The current
  and wheel speed trigger a stop. **H** restores normal operation.
- Press **B** to set charge to 12%. The live charge rule triggers a return
  even without a forecast. Steering manually exits automatic control.

This experiment requires local `terrain.keras` and `battery.keras` weights in
`outputs/models` and the processed `terrain.csv`, `terrain.npy` and
`battery_test_b.csv` in `data/processed`. The real-data commands below
recreate them. The demo reads no future charge targets or terrain annotations.

### What the decisions mean

Each 50-pixel map cell gets a randomly assigned held-out JPL photo patch.
The simulator samples the tile 18 pixels ahead and runs the CNN on that
patch. The 32 × 32 drawn camera remains a separate view. The tiles do not
measure the physical properties of the drawn map. The MLP uses the recorded
RoboBATT window closest to the simulated charge percentage. Its five-minute
forecast describes that 48 V recording. It is **not a calibrated forecast of
the 12 V rover**. Inputs from the two studies are independent. The simulator
combines the predictions for a control experiment, with inference cached
per patch or recording. Manual controls bypass this policy.

The fixed waypoint route supplies steering. The speed limits are 72% for
soil, 54% for sand, 42% for rocky terrain and 46% below 65% confidence.
Forecasts at or below 25% cap commands at 46%. A forecast or measured
charge at or below 20% requests a return at up to 45% along fixed corridors.
The rover checks docking with its full footprint. Forward clearance below
12 pixels, a critical battery, or high current with low wheel speed can
stop motion. The controller never reads the injected fault label.

### Controlled comparison

Run these commands from the DuneSense folder using the course environment.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m demo.simulator --ai --snapshot
& $python -E -s -B -m demo.simulator --ai --smoke-test
& $python -E -s -B -m controller.evaluate
```

Each controller ran the same 50 scenarios, ten each for normal driving,
reserve charge, sudden low charge, a motor fault and an obstructed path.
Seeds 42–91 fix initial pose, charge, disturbances and test timing. Each
trial ends at docking, a protective stop, contact, electrical failure or
60 simulated seconds. A full survey visits all waypoints and stops on the
pad. Early returns count separately. A hold means the rover stopped without
completing the route. All controllers use the same steering and range checks.
The sensor controller adds live electrical checks and return behavior.

| Controller | Full surveys | Early returns | Holds | Stalls | Mean peak current |
| --- | ---: | ---: | ---: | ---: | ---: |
| Range only | 30 | 0 | 10 | 10 | 2.87 A |
| Range and electrical sensors | 10 | 20 | 20 | 0 | 2.82 A |
| Sensors and both models | 10 | 20 | 20 | 0 | 2.48 A |

All three docked in 30 runs. None recorded collisions, brownouts or timeouts.
Overload protection already prevented stalls without the neural networks.
Normal surveys took 29.16 seconds on average with both models and 25.14
seconds with sensors alone. Lower average peak current does not demonstrate
lower total energy use or improved field safety. Both data sources were
previously evaluated separately and no synchronized real rover trial has run.

[Survey preview](outputs/charts/ai_survey.png) ·
[Run log](outputs/metrics/survey_episodes.csv) ·
[Comparison](outputs/metrics/survey_comparison.csv) ·
[Survival and outcomes](outputs/charts/ab_survival_comparison.png) ·
[Survival data](outputs/metrics/ab_comparison.csv)

The evaluation checks that each seed has three matched runs and that each
decision log accounts for the full simulated duration. It recomputes the
summary before plotting. Survival here means avoiding a stall, brownout or
collision up to the end of the trial. A protective stop counts as survival.
Report full surveys and early returns separately. To verify the existing logs
and redraw the chart without rerunning the simulator, use

```powershell
& '..\..\venv\Scripts\python.exe' -E -s -B -c "from controller.evaluate import verify_and_plot; print(verify_and_plot())"
```

## Drive the rover

Double-click **Start-Simulator.cmd** or run this command in PowerShell from
the DuneSense folder.

```powershell
& '..\..\venv\Scripts\python.exe' -E -s -B -m demo.simulator
```

Select **Start survey** to reset and follow nine waypoints through the high-drag
patch and back to base. The rover stops and charges at the pad. Watch its
current rise and speed fall as it crosses the striped sand. The dotted green
line shows the planned route. The dark line shows the actual path.

| Control | Effect |
| --- | --- |
| Up / down or W / S | Take manual control and drive forward or backward |
| Left / right or A / D | Steer while moving, or turn in place |
| Space | Pause or resume |
| B | Select the low-battery preset at 12% charge |
| M | Select a motor fault with a full battery. Hold forward for two seconds to test a stall |
| H | Restore a healthy motor and full charge at the current position |
| R | Reset to the starting pose in manual mode |
| Escape | Close the window |

The 600 × 400 arena uses pixels and seconds. Seven rays cover 120 degrees.
Clearance is measured from the rover's circular footprint. Red rays indicate
less than 35 pixels of clearance and 165+ means no hit within range. Rocks and
walls block motion. The six signs are visual landmarks. The scripted tour
does not interpret signs or run the CNN or MLP. Its 32 × 32 camera renders
the simulated scene and is separate from the real training photographs.

The demonstration battery uses a nominal 12 V supply, 0.18 ohm internal
resistance, 1.2 Wh effective capacity and deliberately accelerated charging.
Voltage drops under load and stored energy decreases with load power and time.
Charging requires the whole rover on the pad with both wheel commands zero.
Voltage below 9 V triggers a brownout. Sustained current above 4.8 A for
two seconds triggers a stall. These are illustrative simulation settings.
Hardware calibration and validation are still required.

For a preview, append `--snapshot` to the command. It writes
[a survey frame](outputs/charts/simulator.png) without opening a window.
Use `--smoke-test` to exercise a real Tk window and close it automatically.
The simulator requires no downloads, physical camera or model weights.

### Measured results

The 12-epoch run used 201 training photos, 100 validation photos and 100 test
photos. Frame-level splitting yielded 18,082 training, 9,050 validation and
8,914 test patches. The smaller pilot had already evaluated five of those test
photos. The primary result below excludes them.

| Test group | Patches | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| 95 photos outside the pilot, CNN | 8,439 | 86.5% | 0.785 |
| Same 95 photos, always predicting soil | 8,439 | 69.3% | 0.273 |
| All 100 official test photos, CNN | 8,914 | 86.4% | 0.788 |

On the 95 fresh photos the CNN found 449 of 569 sand patches (78.9% recall).
Of the 760 patches predicted as sand, 311 were soil or rocky (59.1% precision).
Before hardware use, validate on different locations, cameras and ground
conditions. The saved model passed a reload comparison. Median CPU prediction
time was 14.65 ms over 50 single patches, excluding image capture and cropping.

- [Saved CNN](outputs/models/terrain.keras)
- [Evaluation and split IDs](outputs/metrics/terrain.json)
- [Validation curve and full official test matrix](outputs/charts/terrain.png)
- [Motor and battery investigation](analytics/HEALTH_FINDINGS.md)

### Battery forecast results

The battery MLP estimates how much the battery management system's reported
charge will drop in the next five minutes. It uses five minutes of pack
measurements. The motor bench and terrain photos have no matching timestamps
or hardware, so neither is an input. Motor faults remain outside this model.

| Forecast on routine B | Mean absolute error in percentage points |
| --- | ---: |
| Keep charge unchanged | 1.864 |
| Extend the previous five-minute trend | 0.352 |
| Subtract the training median drop of 2 points | **0.256** |
| Keras MLP | 0.316 |

In the original benchmark, all four methods used the same 50 forecast times. The median-drop rule had
the lowest average absolute error. The MLP's largest error occurred near
depletion, when it predicted 7.43% and the robot later reported 5.60%.
These results cover one test routine on a robot with 48 V packs. Both runs
were inspected during the feasibility audit. New runs on the intended hardware
are needed before using these estimates for return-to-base decisions.

Training used the first 80% of routine A and validation used the remaining
20%. The split precedes window creation. Each window keeps both the five-minute
history and future target inside its partition. The 1,188 training and 252
validation examples overlap within their own partitions at ten-second spacing.
Routine B was reserved for evaluation at five-minute spacing.

The two hidden layers have 64 and 32 ReLU units with 20% dropout after the
first. Adam minimized Huber loss on charge drop. Validation MAE selected epoch
23 of 33. The model includes training-only feature normalization. Use
`models.battery.forecast(net, history)` with the reloaded Keras model and
3,001 consecutive 10 Hz samples in the RoboBATT format. This function computes
the eight features and converts predicted drop into a charge percentage.

- [Saved MLP](outputs/models/battery.keras)
- [Error chart](outputs/charts/battery.png)
- [Forecasts and actual readings](outputs/metrics/battery_predictions.csv)
- [MLP metrics and training history](outputs/metrics/battery.json)

The model, charts and raw measurements are local artifacts. Recreate them
with the commands below after cloning.

## Verify the setup

Run these commands in Windows PowerShell 5.1. The script uses the existing
Python 3.12 environment at the course repository root. No activation is needed.

```powershell
Set-Location -LiteralPath 'D:\5th sem\ann & deep learning\projects\DuneSense'
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File '.\setup.ps1'
```

The execution policy applies only to the launched PowerShell process. The
script prints the interpreter path, runs pip check, creates missing storage
directories and runs three tests covering paths, RGB images and telemetry
arithmetic. Repeating the check preserves existing datasets.

To install the pinned packages in a fresh course environment, append
`-Install` to the script command. This updates the shared course environment.
The current requirements include TensorFlow and Keras for CPU training.

To run the same tests directly with Python from this directory, use

```powershell
& '..\..\venv\Scripts\python.exe' -E -s -B '.\config.py'
& '..\..\venv\Scripts\python.exe' -E -s -B -m unittest discover -s tests -p 'test_setup.py' -v
```

## Real data

Run from the DuneSense directory after setup. The downloads require internet
access. The image archive is approximately 979 MB. The health audit requests
just the two pack telemetry tables and one motor workbook. The downloader
resumes interrupted transfers and checks publisher hashes or ZIP member CRCs.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B fetch_real.py health
& $python -E -s -B -m analytics.health_audit
& $python -E -s -B -m models.battery
& $python -E -s -B fetch_real.py vision
& $python -E -s -B datasets_real.py
& $python -E -s -B -m models.terrain
& $python -E -s -B -m pytest -q
```

Run each command after the previous command succeeds. Rerunning training
replaces the derived model and report with the same name. Raw inputs stay
unchanged. To reproduce the small pipeline check use `datasets_real.py --pilot 24`
and `-m models.terrain --pilot 24 --epochs 12` with the same Python interpreter.

### What the CNN predicts

The CNN reads one RGB ground patch, resized from 64 × 64 to 32 × 32. The
training script retains the publisher's frame splits and ignores duplicate
exposures outside the lists. At least 80% of each patch must share a mapped
label. SAND and SOIL use the original categories. ROCKY combines ballast,
rock, bedrock and rocky terrain. An ambiguous region is excluded. The inputs
are photographs, never the annotation masks. Training uses horizontal flips
and balanced sampling. Validation and test sets keep their natural frequencies.

The model uses three convolution blocks and global average pooling. Validation
macro F1 selects the weights. The metrics include patch counts, original frame
IDs, per-class scores, latency and a majority baseline. The separate fresh
score excludes five pilot test photos. All photographs come from the same
site on a single day. A terrain prediction does not establish route clearance,
obstacle distance, safe speed, or recognition of signs and charging stations.

### Sources

- [JPL Mars Yard Database](https://doi.org/10.22002/D1.1332), Semantic Dataset 1.
  Y. Iwashita, K. Nakashima, A. Stoica and R. Kurazume, “TU-Net and TDeepLab:
  Deep Learning-based Terrain Classification Robust to Illumination Changes,
  Combining Visible and Thermal Imagery,” IEEE MIPR, 2019.
- [F.A.I.R. brushed DC motor measurements](https://zenodo.org/records/4314249),
  processed data workbook. This is one accelerated wear experiment.
- [RoboBATT](https://doi.org/10.5281/zenodo.21853137), H. Liu, F. Guo and S. Xiao,
  compact release v1.0.0, CC BY 4.0. The audit applies the release's time
  windows and summarizes the original battery management system reports.

## Project layout

| Path | Purpose |
| --- | --- |
| `config.py` | Paths, seed 42, scene dimensions and label sets |
| `sim/` | Arena, rover, sensors and raw data generator |
| `data/raw/` | Original telemetry, camera frames and image labels |
| `data/processed/` | Cleaned features and dataset splits |
| `analytics/` | Data quality checks, feature engineering and charts |
| `models/` | CNN and MLP training and prediction code |
| `controller/` | Decisions and paired scenario experiments |
| `demo/` | Simulation and webcam interfaces |
| `outputs/` | Saved models, metrics and charts |
| `tests/` | Automated checks |

Git ignores raw data, processed data and experiment outputs. Run the setup
script after cloning to recreate their directories. Keep the original
proposal and project handoff in the parent `projects` folder.
