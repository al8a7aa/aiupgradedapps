# Data

## Dataset used
**Eyes-Defy-Anemia**: https://www.kaggle.com/datasets/harshwardhanfartale/eyes-defy-anemia
(also on IEEE DataPort: https://ieee-dataport.org/documents/eyes-defy-anemia)

Conjunctiva (inner eyelid) photos from Italy and India. Each patient folder holds the eye photo and hand-segmented crops
(`_palpebral`, `_forniceal`, `_forniceal_palpebral`). `Italy.xlsx` and `India.xlsx` give each patient's lab hemoglobin (`Hgb`),
`Gender` and age, keyed by the folder `Number`.

The images are not copied into this repository: they are patient photos distributed under the dataset's own terms.
Download them from Kaggle (free account) and upload the zip in step 2 of `AEye.ipynb`, or set `DATA_SOURCE = "kaggle"`.

## How labels are made
Anemic = hemoglobin below the WHO threshold: 12 g/dL for women, 13 g/dL for men. The notebook matches each folder number to its row
in the spreadsheet of the same country, and trains on the `_palpebral` crop.

## Our run
| | |
|---|---|
| Crops found | 216 |
| Matched to a lab result | 200 (Italy 87%, India 100%) |
| Class balance | 89 anemic, 111 not anemic (majority baseline 55.5%) |
| Unreadable files skipped | 55 |
| Split by patient | 98 train, 19 validation, 28 test |

`results.csv` holds every model's metrics from that run. The full run with all outputs is `../AEye_training_run.ipynb`.

## Data used before
We first tried a Ghana conjunctiva dataset (Mendeley `nt7r8hv2pz`, 710 children with ~3,500 augmented copies) and dropped it because
some images were a single solid colour. `../assets/dataset-examples/` shows two crops of the kind both datasets use.
