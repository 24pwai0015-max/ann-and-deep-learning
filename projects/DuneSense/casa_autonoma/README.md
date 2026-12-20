# Casa Autonoma

Open **Start-Casa-Autonoma.cmd** in the DuneSense directory, or open
**index.html** in Chrome or Edge with WebGL enabled. The local copy of
Three.js requires no server, internet access, model downloads or camera
permissions. The scene and characters are original procedural 3D assets.
Open **Start-3D-Delivery.cmd** for an immediate water delivery in follow view.

## A demonstration in three steps

1. Choose **Start delivery**. The rover plans a trip from the salone to
   the kitchen island, loads a glass and returns to Lorenzo. The turquoise
   dots show the current path. The gold marker marks its immediate goal.
2. During collection, open **Requests** and choose **Move recipient to
   another room**. Lorenzo will head for the office. The rover must locate
   his current simulated position to deliver. Click a person to create a
   request or type a supported phrase such as `Bring Isabella tea`.
3. Once the glass is on the tray, open the sliders icon and choose
   **Low battery**. The robot diverts to the pad, charges to 85% and
   resumes with its cargo. Change speed from 1× to 2× or 4× for a shorter
   demonstration. Open **Research** to inspect the result.

## Controls

| Control | Action |
|---|---|
| 1 | Follow rover |
| 2 | First-person view |
| 3 or minimap | Overhead plan. Click clear floor while idle to navigate |
| 4 | Cinematic orbit |
| 5 | Show the seven range rays |
| 6 | Free camera with WASD movement |
| Drag or scroll | Rotate the view or adjust zoom where supported |
| H | Hide or restore the interface |
| Space | Pause or resume |
| Esc | Close a panel or finish placing obstacles. Otherwise stop and clear jobs |
| Sliders icon | Manual drive, go to room, recharge, kitchen door, simulated faults and reset |
| Camera | Camera choices, route visibility, evening lighting and graphics quality |

Use **Eco** on slower computers. It reduces resolution and disables the
reflection pass. When using manual drive, W/S drive and A/D turn. Leave free
camera mode to drive the robot. Repair a simulated motor fault in Controls.
If the route is completely sealed, clear the blockage or cancel the request.

## What is simulated

There are 13 selectable destinations on one navigable level, including the
garden and charging pad. The decorative stairs have an underpass to the
dining hall. The seven residents have selectable requests. Antonio walks
through the salone. Other residents can move during an active delivery.
The request parser accepts limited phrases using a built-in item and
resident name. The scheduler prioritizes urgency, waiting time and pickup
distance. Auto requests are optional.

The 30 Hz simulation uses a 0.25 m A* grid, continuous segment checks,
a circular chassis, rectangular furniture bounds and a cost penalty for
carpets and garden paths. Wheel velocities, acceleration, turning, the
tray transfer, seven forward range readings, motor current and charging
are illustrative. The planner knows the floor plan and object poses.
There is no physical grasping, liquid physics, live camera recognition,
voice input, SLAM or physical battery calibration. Furniture bounds and
tray clearances are approximate. Contact counts use the simulated chassis.

## Model inputs and decisions

The browser runs both networks locally. The [indoor model notes](INDOOR.md)
cover training, the real dataset, model selection and evaluation.

* An independent virtual camera looks straight down under the rover. Its
  32 × 32 RGB preview shows a 56 cm square of the scene. It samples at
  up to five frames per simulated second as the rover moves. The CNN sees
  only RGB pixels. The model treats marble-style flooring as tile and the
  patterned rug as carpet. The controller suppresses predictions around the
  dock and on the terrace. A* and simulated drag still use the floor plan.
* The controller gives carpet a 1.75 decision weight. Displayed scores
  are the raw model support for the chosen class. Target speeds are
  1.35 m/s for tile and 0.82 m/s for carpet. Scores below 70% or missing
  camera frames limit the target to 0.70 m/s. Braking takes time.
* The closest mean pack charge selects one of 50 recorded RoboBATT B
  windows. The MLP estimates the next five minutes of discharge for two
  packs. Subtracting the predicted drop from simulated charge gives a
  scenario reserve. The villa has its own simulated discharge rate.
  Reserve at or below 25% limits target speed to 0.62 m/s. At 20.25%
  or lower it requests docking in autonomous mode. The independent
  20% rule remains active. The model targets are illustrative.
* During a delivery, choose **Controls → Test MLP return at 21% charge**.
  Check **Research** for the forecast, return event and speed target.
  The robot charges to 85% before resuming its task. CSV and JSON include
  the floor frame numbers, battery window IDs and predictions. JSON
  also includes checkpoint digests.

## Research data

**Research** displays sensor readings, decision events, travel history
and a visit heatmap. Color traces use separate scales and show up to 100
samples at 2 Hz. CSV contains readings. JSON adds mission summaries,
request timing, distance, estimated Wh and events. Save a log before
resetting or reloading the page. No data leaves the browser automatically.

To archive an exported JSON log locally, run this from DuneSense in
PowerShell, replacing the example filename with the exported log name.

```powershell
& '..\..\venv\Scripts\python.exe' -B .\casa_autonoma\archive.py "$HOME\Downloads\Casa-simulation-EXAMPLE.json"
```

The archive uses `outputs/casa_autonoma/runs.sqlite3`. It deduplicates files
by SHA-256. The runs, telemetry, events and missions tables share run_id.
Keep simulated records separate from real model training data.

## Verification

Run `node tests.cjs` in this folder with battery inference and the
missing-camera fallback. The Node-only simulator has no WebGL renderer.
Use `node tests.cjs --baseline` for comparison and `node neural-tests.cjs`
for the speed and early-return tests. To regenerate the offline bundle
from the selected checkpoints and local processed data, run
`python -m casa_autonoma.export_models` from DuneSense, followed by
`node casa_autonoma/neural-tests.cjs --keras` to compare all inputs.

The main suite checks all 56 item and resident
pairs, seven closed-door routes, 13 destinations and seven changed
destinations. Some trials include low charge. Additional scenarios exercise
the task queue, urgent jobs, stalls, obstacle edits and manual control.
The tests share the browser simulation engine and do not measure physical
robot performance. Use the live frame rate in Research to check rendering.

The runtime library is three@0.160.1, distributed under the MIT license
in vendor/THREE-LICENSE.txt. The pinned package manifest is for developers
who need to restore the local library. Runtime files are index.html,
villa.css, app.js, neural-data.js, neural.js, sim.js, villa.js and
vendor/three.min.js. The automatic launcher also uses delivery.html.
