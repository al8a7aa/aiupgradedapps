# Hackathon medical AI notebooks

- **`AnemiaEye.ipynb`** (main project): needle-free anemia screening from a photo of the inner eyelid (Eyes-Defy-Anemia dataset)
- `MalariaScan.ipynb` (backup): malaria detection from blood-cell images

## 👁️ AnemiaEye: quick start (Google Colab)
1. Dataset: **Eyes-Defy-Anemia** downloads automatically from Kaggle (fallback: download the zip from https://www.kaggle.com/datasets/harshwardhanfartale/eyes-defy-anemia and set `DATA_SOURCE = "upload"`)
2. Open `AnemiaEye.ipynb` in Colab → **Runtime → Change runtime type → T4 GPU**
3. Run the cells in order
4. The notebook auto-detects images + the hemoglobin spreadsheet (label = Hb below the WHO threshold: 12 g/dL women, 13 g/dL men).
   If detection fails, set `HB_COLUMN` / `ID_COLUMN` in the CONFIG cell.
5. It compares 3 models (color features, CNN features, fine-tuned CNN), picks the best on validation, reports test accuracy,
   sensitivity/specificity, AUC, 5-fold CV, Grad-CAM, and launches a Gradio app with a public link.

Slide images produced: `samples.png`, `hb_distribution.png`, `evaluation.png`, `gradcam.png`.

---

# 🦟 MalariaScan: AI malaria screening from blood smear images

A hackathon project: a CNN (MobileNetV2 transfer learning) that classifies a single blood-cell image as
**infected** or **healthy**, shows a Grad-CAM heatmap of where it looked, and runs as a web app (Gradio).

## Run it (Google Colab)
1. Open `MalariaScan.ipynb` in Colab (File → Upload notebook, or File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all** (about 15 minutes in total)
4. The last cell prints a public `gradio.live` link: that's the app.

## What you get for the presentation
| File | Use |
|---|---|
| `samples.png` | Slide: what the data looks like |
| `training_curves.png` | Slide: training process |
| `evaluation.png` | Slide: **test accuracy**, confusion matrix, ROC curve |
| `gradcam.png` | Slide: explainability |
| `malariascan.keras` | The trained model |

## Facts for the slides
- **Dataset:** NIH Malaria Cell Images, 27,558 images, 50% infected / 50% healthy (balanced, so accuracy is a fair metric)
- **Split:** 80% train / 10% validation / 10% test (test images never seen in training)
- **AI task:** supervised binary image classification
- **Model:** MobileNetV2 pre-trained on ImageNet + new head; phase 1 trains the head, phase 2 fine-tunes the top 40 layers
- **Published results on this dataset:** ~95–98% accuracy (e.g. [PMC7601431](https://pmc.ncbi.nlm.nih.gov/articles/PMC7601431))

`build_notebook.py` regenerates the notebook if you edit it.

⚠️ Screening aid only, not a medical diagnosis.

## 🌐 The web app (`app/`)
Step 13 of `AnemiaEye.ipynb` packages the trained model into a web app and publishes it as a free Hugging Face Space
(permanent link, works on phones). `app/app_template.py` is the app layout; the build script fills in the notebook's own
preprocessing/prediction functions to produce `app/app.py`, so the web app and the notebook always run the same code.
Run locally (after step 13 created `anemiaeye_webapp/`): `cd anemiaeye_webapp && pip install -r requirements.txt && python app.py`
