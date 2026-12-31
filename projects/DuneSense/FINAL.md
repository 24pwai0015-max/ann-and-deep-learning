# DuneSense | Final experiment

The course ZIP contains the runnable indoor study, the original browser demo with a live power safeguard, and a separate candidate CNN. Extract the ZIP before running it. The PDF report and PowerPoint accompany the ZIP.

## Run the demonstration

Open casa_autonoma/delivery.html in Edge or Chrome with WebGL enabled. This starts a water delivery. The model preview shows the floor under the robot. Research displays live power, speed, estimated reserves and the decision log. Click the controls icon after pickup and select **Test MLP return at 21% charge**. The rover should return to charge, then complete delivery. No camera, network or credentials are required.

## Run the submitted notebook

Use Python 3.12 on a 64-bit computer. From the extracted DuneSense directory, run these PowerShell commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-camera.txt jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab DuneSense.ipynb
```

Use the environment's Python kernel and run all cells in order. The OpenCV dependency resizes images. The notebook never requests camera access. Edit photo_path in section 6 to test an additional tile or carpet photograph. For a command-line run, use python execute_study.py with the same dependencies. This executes the cells and replaces the notebook with fresh outputs. All training runs use fixed seeds, but hardware can affect floating-point results.

## Real photographs at 224 × 224

Use section 9 of the notebook to classify a new tile or carpet photograph with [DuneSense224.keras](outputs/advanced/DuneSense224.keras). The input is a batch of RGB images on a 0–255 scale. A positive output means carpet. The margin is not a probability.

The frozen MobileNetV2 and trained ridge classifier scored 149/149 on the previously used test split. Five folds grouped by appearance gave 1,279/1,320 (96.9%). These images share environments. Neither check establishes accuracy in unseen buildings. A separate comparison against the Zenodo release found 104 additional carpet images after filtering. All were classified as carpet. This single-class check is excluded from accuracy estimates.

The course ZIP includes the selected feature cache, held-out pixels and labeled split. The notebook refits the head, runs the grouped analysis and reloads the complete model. For a fresh backbone comparison, restore the source archive as data/raw/floors-main.zip and the GitHub recursive tree as data/raw/indoor-tree.json alongside the processed split. Use a fresh outputs/advanced directory and run these commands in order. The first extraction requires Keras ImageNet weights.

```powershell
python -m models.floor224
python -m models.transfer224
python -m models.texture_head
python -m models.export224
python -m models.floor_audit
```

For the optional release comparison, place IndoorSurfaceDataset.zip from reference 1 in outputs/advanced/indoor-full.zip and run python -m models.extra_floor_check. The distributed held-out RGB images and feature cache are resized or derived from reference 1 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

To verify the grouped result from the public repository alone, run `python -m models.floor_audit` in DuneSense. The public copy includes labels, split assignments, cached MobileNetV2 features and test pixels. The full notebook also needs the processed images and RoboBATT data in the course ZIP.

## How to interpret the files

- outputs/indoor/extended.keras is the 58,498-parameter deployed spatial CNN. The browser uses a carpet decision weight of 1.75.
- outputs/final/floor.keras is the extra-training candidate. Average original and horizontally reflected predictions and use the decision weight in selection.json. The candidate gained one correct photo but missed more simulated rugs. The browser retains the earlier CNN.
- outputs/optimization/architectures/mlp_residual_44.keras is the deployed two-pack MLP. The final study tried a smaller learning rate and retained the prior model. outputs/final/battery.keras contains the selected weights. The input preprocessing and charge decoder are in models/virtual_battery.py.
- outputs/final contains predictions, plots, curve data, baseline comparisons and parameter searches. A battery error of 0.098 means 0.098 percentage points. Recorded pack replay and the independent 15-second simulated power projection are different signals.
- To check the bundled inference and navigation with Node 22, run node casa_autonoma/neural-tests.cjs --keras --camera and node casa_autonoma/tests.cjs. See casa_autonoma/INDOOR.md for camera checks.
- The selected course package focuses on the indoor task. Earlier outdoor surveys and retraining from original archives require separate source downloads. The public Git repository excludes course data and raw checkpoints. The classroom ZIP includes the processed inputs for the final study.

## Data and attribution

1. A. Demirtaş, G. Erdemir and H. Bayram. Indoor Surface Classification for Mobile Robots. https://zenodo.org/records/8415260 and https://github.com/FieldRoboticsLab/Dataset-for-Indoor-Surface-Classification . The included subset contains resized tile and carpet images with duplicates removed. See data/processed/indoor.json for the manifest.
2. H. Liu, F. Guo and S. Xiao. RoboBATT, version 1.0.0. https://zenodo.org/records/21853137 . The two battery entries are compressed archive ranges. The analysis uses the authors' time bounds. See data/raw/00_README_ROBOBATT.md.
3. Both datasets above are under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . The original spatial filters derive from JPL Mars Yard imagery, https://data.caltech.edu/records/4vx4w-j7627 . Three.js is distributed under its included MIT notice.
4. OpenAI Codex assisted with programming, experimental analysis, testing, documentation and presentation preparation.
