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
