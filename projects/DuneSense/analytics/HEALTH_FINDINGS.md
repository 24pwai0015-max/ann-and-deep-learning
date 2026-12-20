# What DuneSense can learn from real telemetry

**Recommendation.** Keep the training median drop as a benchmark for
five-minute forecasts. Keep motor fault diagnosis pending until
there are independent, labeled rover runs. A current measurement from a motor
bench cannot be matched to a particular instant on an unrelated mobile robot.

## Evidence

The [F.A.I.R. motor workbook](https://zenodo.org/records/4314249) supplies
377 measurements from one accelerated wear experiment lasting about 35 minutes.
The five selected fields have complete values. The measured temperature of
the motor ranges from 26.0 to 71.5 °C. The workbook does not assign a
verified fault class to each row. Voltage varies over the experiment, so an
apparent change in speed or current can reflect the test procedure. Treat
these measurements as exploratory evidence of how the signals change together.
An alternative regression target is future motor temperature, subject to
validation across multiple independent motors and loads.

[RoboBATT](https://doi.org/10.5281/zenodo.21853137) describes two unloaded
routines on a mobile dual-arm robot with two parallel 48 V packs. The table
below uses the authors' analysis intervals. The original rows include setup
and disconnection periods. The controller records reports at 10 Hz and may
repeat values between updates. The number of independent routines is two.

| Measurement | Routine A | Routine B |
| --- | ---: | ---: |
| Original rows | 162,077 | 156,614 |
| In the analysis interval | 155,924 | 154,773 |
| Mean pack voltage range (V) | 46.75–50.00 | 46.50–50.00 |
| Reported mean charge range (%) | 3.8–100.0 | 1.0–98.8 |
| Rows with any of 13 battery fault flags | 0 | 0 |
| Five-minute forecasts | 50 | 50 |
| Keep current charge unchanged, MAE (percentage points) | 1.808 | 1.864 |
| Extend the preceding five-minute trend, MAE (percentage points) | 0.404 | 0.352 |

The battery fault fields do not establish whether the drive motors were
healthy. The reported charge percentages have no independent reference
measurement. The 48 V readings cannot be reused directly as 12 V thresholds.

## MLP evaluation plan and hardware follow-up

1. Predict the change in reported charge over the next five minutes using
   current charge, voltage, current draw, temperatures and recent changes.
   Use only measurements available up to prediction time. Keep future targets
   and history inside the same run and partition.
2. Use one routine for development with a chronological validation block.
   Leave a time gap wide enough for both the history and forecast horizon.
   Fit scaling on training windows only. Evaluate on the other whole routine.
   These two routines have already been inspected for feasibility. Reserve a
   new robot run for an independent deployment check.
3. Compare mean absolute error (MAE) in percentage points with both baselines
   on identical windows. The trend baseline clips the projected charge to
   0–100%. The average of its two equally sized evaluations is 0.378 points.
   Keep the simpler forecast if the neural network adds no measurable benefit.
4. For the future rover, collect synchronized battery, commanded speed, wheel
   encoder, motor current and temperature logs with verified condition labels.
   Validate on held-out hardware runs. Keep charge warnings and motor faults
   separate since they can occur simultaneously.

The [completed experiment](../README.md#battery-forecast-results) used routine
A for development and routine B for evaluation. On the latter, MLP mean
absolute error was 0.316 percentage points. The simple median-drop rule
scored 0.256, so the current results do not justify switching to the MLP.

The eventual controller can consider a terrain prediction and a charge
forecast from the same rover at the same time. No records were paired across
these datasets. No MLP or combined controller was trained in this audit.

Run `python -m analytics.health_audit` with the course interpreter from the
project root to reproduce the measurements in `outputs/metrics/health_audit.json`.
