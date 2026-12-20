# DuneSense virtual robot · Architecture comparison

Open **Start-Architecture-Survey.cmd**, press **Start survey** and use **F** during the route to trigger a forecast-based return. The panel names the selected Spatial CNN and Residual MLP. **Start-Optimized-Survey.cmd** still runs the earlier pair. The 3D villa runs separately.

[Comparison chart](outputs/optimization/architectures/comparison.png) · [Learning curves](outputs/optimization/architectures/learning_curves.png) · [Confusion matrices](outputs/optimization/architectures/confusion.png) · [Survey preview](outputs/charts/architecture_survey.png)

## What changed

The Spatial CNN improved Hainan field accuracy from 82.99% to 84.49%. JPL accuracy barely changed, from 90.85% to 90.90%. INSA accuracy fell from 95.83% to 75%. All 24 central patches of the second sand photo were classified as soil. This is one repeated error in a four-photo laboratory test.

On the same 50 battery forecasts, the selected Residual MLP reduced root mean squared error from 0.243 to 0.150 percentage points and the largest low-charge overestimate from 1.200 to 0.196. Its mean absolute error rose from 0.088 to 0.098. The new pair is useful for showing these trade-offs in the simulator. The earlier pair remains a useful comparison.

## Four CNN designs

| Architecture | Total parameters | JPL accuracy | Macro F1 | Sand precision | Sand recall | Field accuracy | Lab accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two blocks | 19,347 | 89.70% | 0.839 | 71.20% | 81.69% | 76.04% | 100% |
| Global average | 34,963 | 90.30% | 0.843 | 67.57% | 84.75% | 80.21% | 75% |
| Multiscale | 50,323 | 90.81% | 0.853 | 72.34% | 82.88% | 80.32% | 100% |
| **Spatial** | **58,547** | **90.90%** | **0.856** | **74.58%** | **82.54%** | **84.49%** | **75%** |

The two-block model pools mean and peak activations from the first two convolutional blocks. Global average uses the mean from the third block. Multiscale combines mean and peak activations across all three blocks. Spatial adds a learned 1 × 1 convolution on a 2 × 2 grid from the last feature map. It summarizes local responses before combining them with the multiscale features.

All four designs reuse frozen JPL filters. The classifiers and the extra spatial convolution were trained for 45 epochs with seed 42, 80 batches per epoch and 128 examples per batch. Each batch included 88 JPL, 32 field and eight lab patches. All candidates received the same training draws, learning rate schedule, horizontal reflections, and validation search over neighborhood mixing and sand weights. This comparison measures feature reuse and classifier design. It does not measure variance across CNN initializations.

The validation score weights JPL macro F1 at 55%, JPL sand recall at 15%, Hainan accuracy at 22% and INSA accuracy at 8%. Spatial ranked first at epoch 42. Its validation macro F1 alone was slightly below Multiscale. The selected model used 60% neighbor weight and doubled sand scores for a rocky first choice. On the repeated JPL test set, the 95% paired bootstrap interval for the macro F1 change versus the previous optimized model was −0.0076 to +0.0099 across 2,000 resamples of whole photos. This does not establish a clear JPL improvement.

The JPL benchmark has 8,914 patches from 100 photos. Hainan has 864 patches from 96 crops across 24 source images. INSA has 96 patches from four photos. Adjacent patches are correlated. Only JPL includes all three reference classes. The confusion matrices and macro F1 column use JPL.

[Validation choices](outputs/optimization/architectures/cnn_selection.json) · [Test scores and CPU times](outputs/optimization/architectures/terrain_results.csv) · [Per-patch decisions](outputs/optimization/architectures/terrain_predictions.csv) · [Spatial CNN weights](outputs/optimization/architectures/cnn_spatial.keras)

## Three robot MLP designs

Each MLP receives nine features from the trailing five minutes for each robot pack. It predicts the number of downward charge updates, grouped as zero, one, two, or at least three. A common decoder converts the predicted distribution to a charge forecast. All errors below are percentage points of reported charge.

| Architecture | Parameters | MAE across three seeds, mean ± sample SD | Representative seed | Representative MAE | Representative RMSE | Low-charge MAE |
|---|---:|---:|---:|---:|---:|---:|
| Shallow, 16 units | 228 | 0.121 ± 0.062 | 43 | 0.138 | 0.191 | 0.220 |
| Standard, 32 then 16 | 916 | 0.089 ± 0.025 | 42 | 0.102 | 0.146 | 0.155 |
| **Residual, 48-unit skip connection then 16** | **6,036** | **0.083 ± 0.027** | **44** | **0.098** | **0.150** | **0.128** |

Routine A was split chronologically before windowing. The first 80% supplied 4,750 pack examples. The remaining 20% supplied 252 validation windows. Each architecture used seeds 42, 43 and 44, 45 epochs, Adam at 0.002, and batches of 96. We evaluated both mean and median decoding on validation. To penalize large forecast errors and missed reserve alerts, validation cost was MAE + 0.4 × RMSE + 0.25 × low-charge MAE + 0.005 × early alerts + missed alerts. Lower is better.

The lowest mean validation cost across seeds selected the architecture. The middle-ranked seed by validation cost represented each architecture in the survey. The selected Residual MLP used seed 44, epoch 11 and mean decoding. It caught the reserve event across all three validation runs. Each of the other architectures missed one warning window in one run. The windows overlap around one event, so their count does not measure performance on independent discharges.

All nine checkpoints were scored on the same 50 forecast times in RoboBATT routine B. Seven forecasts began at or below 20%, and only one crossed the reserve boundary. All three representative runs caught this crossing. The three-seed mean describes training variability on these records. It is separate from the single checkpoint used in the survey.

[Validation choices](outputs/optimization/architectures/mlp_selection.json) · [All nine scores](outputs/optimization/architectures/battery_results.csv) · [Forecasts](outputs/optimization/architectures/battery_predictions.csv) · [Residual MLP weights](outputs/optimization/architectures/mlp_residual_44.keras)

## Virtual survey results

The 12 CNN–MLP combinations and three controls each ran the same 50 scenarios. All 750 runs ended without collisions. Each configuration completed ten normal trips, returned early in twenty cases and stopped protectively in twenty. Model selection did not change mission completion. The simulator replays real inputs by map tile and charge level, and uses simulated motion and sensor rules.

| Controller | Mean peak current across all cases | Normal trip time | Normal trip energy |
|---|---:|---:|---:|
| Sensors | 2.824 A | 25.14 s | 0.1119 Wh |
| Sensors and Spatial CNN | 2.699 A | 29.01 s | 0.1143 Wh |
| Sensors and Residual MLP | 2.661 A | 25.14 s | 0.1119 Wh |
| Both selected models | 2.535 A | 29.01 s | 0.1143 Wh |

Changing MLP architecture did not change these controller metrics at a fixed CNN. The scenarios offer limited discrimination near the docking threshold. The learning curves show decreasing training loss and fluctuating validation error, especially for the MLPs. This supports choosing checkpoints on validation performance. The tests reuse earlier benchmarks, so the results should be presented as a controlled course experiment.

[All combinations](outputs/optimization/architectures/survey.csv) · [Episode log](outputs/optimization/architectures/episodes.csv) · [Prior experiments and data sources](MODEL_STUDY.md)

## Reproduce

Use the existing course environment, real data, JPL photo grids, base CNN and previous virtual survey predictions. Run from the DuneSense folder. All new artifacts are saved under `outputs/optimization/architectures`. Training freezes both selections before evaluation. The interactive launcher checks model hashes and computes predictions on demand. The batch simulator replays those predictions without reading ground truth.

```powershell
$python = '..\..\venv\Scripts\python.exe'
& $python -E -s -B -m models.architecture_cnn
& $python -E -s -B -m models.architecture_mlp
& $python -E -s -B -m analytics.architecture_study
& $python -E -s -B -m analytics.architecture_survey
& $python -E -s -B -m analytics.plot_architectures
& $python -E -s -B -m demo.simulator --study --snapshot
& $python -E -s -B -m pytest -q -p no:cacheprovider tests
```
