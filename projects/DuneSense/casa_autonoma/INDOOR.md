# Indoor floor recognition in Casa Autonoma

The Spatial CNN classifies the pixels from a camera mounted below the simulated rover. The two classes are **tile** (including the villa's marble-style tiles) and **carpet** (including the woven rug). The system cannot distinguish marble from other tile materials. The dock and outdoor terrace are excluded by the controller. The CNN has no access to the rover's coordinates, map labels, or room names. The map still drives A* navigation and simulated friction.

## Data and attribution

Asiye Demirtaş, Gökhan Erdemir and Haluk Bayram, [Indoor surface classification for mobile robots](https://pmc.ncbi.nlm.nih.gov/articles/PMC10803017/). The [dataset](https://zenodo.org/records/8415260) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files came from the [authors' GitHub mirror](https://github.com/FieldRoboticsLab/Dataset-for-Indoor-Surface-Classification) at dataset tree `9f66579e36bc041092a0b4faf8a1b9aaf6eea90a`.

The mirror contained 1,970 images, fewer than the 2,081 listed in the publication. Of these, 1,397 were carpet or tile. The mansion has no indoor wood flooring. We verified the Git blob digests and removed 76 byte-for-byte duplicates and one more near-copy. When files matched, test took priority over validation, followed by training. The manifest is in `data/processed/indoor.json`. Similar interiors can still occur across splits. This evaluates held-out photos, without establishing generalization to unseen buildings.

| Real photos | Tile | Carpet | Total |
|---|---:|---:|---:|
| Training | 468 | 557 | 1,025 |
| Validation | 62 | 84 | 146 |
| Test | 64 | 85 | 149 |

## Model selection

The original outdoor CNN remains available for the 2D survey. The indoor model reuses its three convolutional blocks with a new two-class spatial head. Training used RGB resizing, crops, rotations, flips, brightness and tint variation. The second run adapted batch normalization and added some grayscale views. Only real photographs and augmentations of them contributed to gradient updates.

We compared the initial and extended checkpoints and carpet weights of 1, 1.25, 1.5, 1.75 and 2 on real validation photos and 128 development views of the villa. The score averaged each set's macro F1, requiring the real validation F1 to stay within 0.02 of the unweighted checkpoint. An initial test score was inspected before the extended experiment. For a formal study, evaluate once more on a previously unseen building.

The browser uses `outputs/indoor/extended.keras` with a carpet decision weight of 1.75. To reduce missed rugs, carpet wins when 1.75 times its score exceeds the tile score. The displayed score stays unweighted and can fall below 50%. When support is under 70%, the robot uses a cautious target of 0.70 m/s.

| Evaluation | Correct | Accuracy |
|---|---:|---:|
| Real test, unweighted CNN | 129/149 | 86.6% |
| Real test, deployed decision | 127/149 | 85.2% |
| Fresh villa views, daytime | 57/64 | 89.1% |
| Fresh villa views, evening | 60/64 | 93.8% |
| Fresh villa views, combined | 117/128 | 91.4% |

The deployed model identified 50 of 64 real tile images and 77 of 85 carpet images. It confused 14 tiles with carpet and 8 carpets with tile. The final mansion check used 64 fresh poses in both lighting modes on the same two materials, with labels from scene geometry. The scene tests exclude mixed boundaries. A separate live WebGL water delivery to Lorenzo took 48.1 simulated seconds with 225 camera observations, both predicted classes and zero simulated contacts. These checks apply to this virtual scene.

## Reproduction from the DuneSense directory

The training archive is `data/raw/floors-main.zip` from the [repository ZIP](https://codeload.github.com/FieldRoboticsLab/Dataset-for-Indoor-Surface-Classification/zip/refs/heads/main). The pinned [image manifest](https://api.github.com/repos/FieldRoboticsLab/Dataset-for-Indoor-Surface-Classification/git/trees/9f66579e36bc041092a0b4faf8a1b9aaf6eea90a?recursive=1) is `data/raw/indoor-tree.json`. Use the project Python environment with the original model checkpoints and RoboBATT recordings.

```powershell
python -m models.indoor_data
python -m models.indoor
python -m models.indoor --extend
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$page = [System.Uri]::new((Resolve-Path 'casa_autonoma/floor-check.html').Path)
$profile = Join-Path $env:TEMP ('DuneSense-IndoorTest-'+[guid]::NewGuid().ToString('N'))
& $edge --headless=new --no-first-run --window-size=480,320 "--user-data-dir=$profile" --dump-dom $page.AbsoluteUri | Set-Content -Encoding utf8 outputs/casa_autonoma/floor-check.html
python -m casa_autonoma.export_models
node casa_autonoma/neural-tests.cjs --keras --camera
node casa_autonoma/score-floor.cjs
& $edge --headless=new --no-first-run --window-size=480,320 "--user-data-dir=$profile" --dump-dom ($page.AbsoluteUri + '#final') | Set-Content -Encoding utf8 outputs/casa_autonoma/floor-final.html
node casa_autonoma/score-floor.cjs --final
node casa_autonoma/tests.cjs
```

Results are in `outputs/indoor/selection.json`, `outputs/indoor/deployed.json` and `outputs/casa_autonoma/floor-final.json`. The browser bundle includes both networks and the recorded battery inputs. The browser needs neither the training archive nor a webcam.
