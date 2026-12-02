<p align="center"><img src="assets/aeye-logo.svg" width="140" alt="AEye logo"></p>

<h1 align="center">AEye</h1>
<p align="center"><b>Anemia screening from a single photo of the eye. No needle, no lab.</b></p>

---

## The problem
Anemia affects about **40% of children aged 6–59 months**, **37% of pregnant women** and **30% of women aged 15–49** worldwide ([WHO](https://www.who.int/news-room/fact-sheets/detail/anaemia)).
Diagnosis needs a blood test: a needle, a lab and a trained technician, which many rural clinics do not have.
Doctors also look for a pale inner eyelid, but that check is subjective.

## What AEye does
AEye makes the eyelid check objective. A health worker takes one phone photo of the pulled-down lower eyelid, and AEye returns:
- the **anemia risk** (supervised binary image classification),
- an **estimated hemoglobin value** (regression),
- the **next step** (get a blood test, or no urgent action),
- a **heatmap** of the tissue the model looked at (Grad-CAM).

It is a **screening aid**: it decides who needs a blood test. It does not replace one.

<p align="center"><img src="assets/screen-landing.png" width="49%" alt="AEye landing page"> <img src="assets/screen-guide.png" width="49%" alt="AEye photo guide"></p>

## How it works
1. **Capture.** A 4-step in-app guide shows how to take a correct photo: good light without flash, lower eyelid pulled down, phone 10–15 cm away, eyes looking up.
2. **Isolate.** MediaPipe face landmarks, or iris detection on close-ups, locate the eye. Colour segmentation in Lab space then keeps only the pink inner eyelid: it removes skin, eyelashes, shadows and glare, and keeps the outer crescent so the crop matches the hand-made training crops.
3. **Assess.** The image is standardised exactly as in training (background removed, cropped, padded, resized), then scored by the trained model.

## Data and model
| | |
|---|---|
| **Dataset** | [Eyes-Defy-Anemia](https://www.kaggle.com/datasets/harshwardhanfartale/eyes-defy-anemia): conjunctiva photos from Italy and India with lab hemoglobin, sex and age |
| **Label** | Anemic if hemoglobin is below the WHO threshold: 12 g/dL for women, 13 g/dL for men |
| **Split** | By patient (train / validation / test), so no patient appears in both training and test |
| **Models compared** | (1) colour features + logistic regression, (2) MobileNetV2 deep features + logistic regression, (3) fine-tuned MobileNetV2 |
| **Selection** | Best model chosen by 5-fold cross-validation (grouped by patient), then reported once on the unseen test set |
| **Augmentation** | Flips, small rotations, zoom and brightness only: colour is never changed, because colour is the medical signal |

### Results
From our training run (`AEye_training_run.ipynb`): 216 eyelid crops, 200 matched to a lab result (89 anemic, 111 not anemic),
145 readable images after skipping 55 unreadable files (the notebook skips files that cannot be opened instead of crashing). Split by patient: 98 train, 19 validation, 28 test.

| Model | Test accuracy | Sensitivity | Specificity | ROC-AUC | 5-fold CV accuracy |
|---|---|---|---|---|---|
| **Colour features + logistic regression** (used in the app) | 67.9% | 78.6% | 57.1% | 0.77 | **78.7% ± 7.9** |
| MobileNetV2 features + logistic regression | 78.6% | 85.7% | 71.4% | 0.76 | 70.1% ± 7.3 |
| Fine-tuned MobileNetV2 | 60.7% | 35.7% | 85.7% | 0.68 | – |

Majority-class baseline: 55.5%. Hemoglobin estimate: mean absolute error 1.88 g/dL.

**What we learned:** a 19-photo validation set picked the fine-tuned CNN, which then detected only 36% of anemic cases on unseen photos.
For a screening tool, missing sick people is the worst error, so the app uses the model with the best cross-validated accuracy
(colour features). The notebook now selects `BEST` by cross-validation, not by the validation set. Grad-CAM also showed the CNN attending to leftover white
backgrounds in some crops, a shortcut we will remove before retraining.

### Reliability upgrade (step 11b)
Small data gives jumpy numbers, so step 11b makes the model and its evaluation as reliable as the data allows:
- **Recovers broken image files** with OpenCV, or from the patient's original eye photo through AEye's own auto-crop.
- **Removes white backgrounds** that were stored as opaque images (the shortcut Grad-CAM revealed).
- **5 × 5 repeated cross-validation**: every photo is scored five times by a model that never saw that patient; results come with a ± range.
- **Compares colour, MobileNetV2-features and an ensemble of both**, keeps the most balanced, and retrains it on all photos.
- **Mirror averaging**: each photo is scored with its mirror image, in training and in the app.
- **Inconclusive zone**: a risk between 40% and 60% is shown as *inconclusive, retake or get a blood test*, and the app reports how accurate it is when it gives a clear result. Photos without enough eyelid tissue are rejected with a request to retake.

Already trained in Colab? Run `app/AEye_reliability_cell.py`, then `app/AEye_UI_update_cell.py`, in the same session.

### Training charts
<p align="center"><img src="assets/results/evaluation.png" width="100%" alt="Model comparison, confusion matrix and ROC curves"></p>
<p align="center"><img src="assets/results/samples.png" width="100%" alt="Anemic and non-anemic eyelid crops with lab hemoglobin"></p>
<p align="center"><img src="assets/results/hb-distribution.png" width="49%" alt="Hemoglobin distribution with WHO thresholds"> <img src="assets/results/results-table.png" width="49%" alt="Results table"></p>
<p align="center"><img src="assets/results/gradcam.png" width="100%" alt="Grad-CAM heatmaps of the fine-tuned CNN"></p>

## Testing on real phone photos
The auto-crop turns an ordinary phone photo into the same kind of image the model learned from.
It was tuned on these photos: a close-up, and two wide shots with skin and fingers in the frame.

| Close-up: crop outline | Close-up: crop | Wide shots: crop outlines |
|---|---|---|
| <img src="assets/autocrop/closeup-outline.png" width="260"> | <img src="assets/autocrop/closeup-crop.png" width="260"> | <img src="assets/autocrop/wide-shots-outlines.png" width="260"> |

<p align="center"><img src="assets/autocrop/all-three-crops.png" width="80%" alt="Eyelid crops from the three test photos"></p>

Original test photos: `assets/test-photos/`. The target shape we asked for: `assets/test-photos/crop-target-annotated.png`.
Dataset crop examples: `assets/dataset-examples/`.

## Run it (Google Colab)
1. Open `AEye.ipynb` in [Google Colab](https://colab.research.google.com) and choose **Runtime → Change runtime type → T4 GPU**.
2. In the CONFIG cell, set `DATA_SOURCE = "upload"` (or `"kaggle"` to download automatically) and `HB_THRESHOLD = None`.
3. Run the cells in order and upload the Kaggle zip when asked. Training takes about 15 minutes.
4. Step 12 launches the AEye web app and prints a public link that opens on any phone.

**Already trained and only want the new interface?** Paste `app/AEye_UI_update_cell.py` into a new cell in the same Colab session and run it. No retraining is needed. It launches the dark AEye interface and switches the app to the model with the best cross-validation score (and updates `config.json` so step 13 publishes that model).

**Run on your own computer:** step 13 creates `anemiaeye_webapp.zip` (press Enter to skip the Hugging Face upload). Unzip it, then run `pip install -r requirements.txt` and `GRADIO_SHARE=True python app.py`.

## Repository
| Path | What it is |
|---|---|
| `AEye.ipynb` | The full pipeline: data loading, labels, training, evaluation, auto-crop, web app |
| `AEye_training_run.ipynb` | Our actual training run, with all outputs and charts |
| `build_aeye_notebook.py` | Generates `AEye.ipynb`; the app's preprocessing is copied from the notebook so both always match |
| `app/app_template.py`, `app/ui_section.py` | The web app (Gradio) and its interface |
| `app/app.py` | The generated web app, as packaged by step 13 |
| `app/AEye_UI_update_cell.py` | Swaps the newest interface into a running Colab session |
| `app/AEye_reliability_cell.py`, `app/reliability_cell.py` | Reliability upgrade for a running session / step 11b of the notebook |
| `data/` | How to get the dataset, how labels are made, `results.csv` with every model's metrics |
| `assets/results/` | Charts from the training run |
| `assets/test-photos/`, `assets/autocrop/` | Real phone photos used to test the auto-crop, and its output |
| `assets/logo/`, `assets/*.png` | Logo and app screenshots |

## Limitations
- Trained on 145 readable photos from two countries. Results need validation on local patients and phones.
- Some crops kept a white background; the next training run will mask it so the model can only use eyelid tissue.
- Lighting and phone cameras change colours: use daylight and no flash.
- AEye is a screening aid, not a medical diagnosis. Always confirm a result with a blood test.

## Next steps
Collect local phone photos with blood tests through partner clinics, run the model on the phone with TensorFlow Lite for offline use, add a colour reference card, and add an Arabic interface.

---
<p align="center">Built during a 5-hour hackathon, December 2026 · [Team name]</p>
