"""Generates MalariaScan.ipynb (a Google Colab notebook). Run: python build_notebook.py"""
import json

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# 🦟 MalariaScan: AI malaria detection from blood smear images

**Problem:** Malaria kills hundreds of thousands of people every year, mostly young children in Africa.
Diagnosis needs a trained microscopist to count parasites by eye, and they are scarce where malaria is common.

**Solution:** A deep learning model that looks at a photo of a single blood cell and says whether it is
**infected (parasitized)** or **healthy (uninfected)**, plus a heatmap showing where it looked.

| | |
|---|---|
| **Dataset** | NIH Malaria Cell Images: 27,558 images, 50% infected / 50% healthy |
| **AI task** | Supervised **binary image classification** |
| **Model** | CNN with **transfer learning** (MobileNetV2 pre-trained on ImageNet) |
| **Metrics** | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix |

> ⚙️ Before running: **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
""")

code("""
# 1) Setup
!pip install -q gradio

import numpy as np, matplotlib.pyplot as plt, tensorflow as tf, tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score, roc_curve)

SEED = 42
tf.keras.utils.set_random_seed(SEED)
IMG_SIZE = 128
BATCH = 64
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
""")

md("""
## 2) Load the dataset
TensorFlow Datasets downloads the official NIH dataset automatically (~340 MB, takes 1–3 min).
Split: **80% train / 10% validation / 10% test**. The test set is never seen during training, and it gives the accuracy we report.
""")

code("""
(train_raw, val_raw, test_raw), info = tfds.load(
    "malaria", split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
    as_supervised=True, with_info=True, shuffle_files=True,
    read_config=tfds.ReadConfig(shuffle_seed=SEED))

CLASS_NAMES = info.features["label"].names        # ['parasitized', 'uninfected']
INFECTED = CLASS_NAMES.index("parasitized")
print("Classes:", CLASS_NAMES)
print("Total images:", info.splits["train"].num_examples)
print("Train / Val / Test:", len(train_raw), len(val_raw), len(test_raw))
""")

code("""
# Look at some examples
plt.figure(figsize=(12, 5))
for i, (img, lbl) in enumerate(train_raw.take(12)):
    plt.subplot(2, 6, i + 1); plt.imshow(img); plt.axis("off")
    plt.title(CLASS_NAMES[int(lbl)], color="red" if int(lbl) == INFECTED else "green")
plt.suptitle("Sample blood cells (red = infected)"); plt.tight_layout()
plt.savefig("samples.png", dpi=150); plt.show()
""")

md("""
## 3) Preprocessing and data augmentation
- Resize every cell to 128×128 (the original images have different sizes).
- Label: **1 = infected, 0 = healthy**, so the model outputs the *probability of infection*.
- Augmentation (random flips, rotations, zoom) only on the training set, to reduce overfitting.
""")

code("""
def prep(img, lbl):
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    y = tf.cast(tf.equal(lbl, INFECTED), tf.float32)   # 1 = infected
    return img, y

AUTO = tf.data.AUTOTUNE
augment = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"),
                            layers.RandomRotation(0.2), layers.RandomZoom(0.1)])

train_ds = (train_raw.map(prep, AUTO).cache().shuffle(2000, seed=SEED).batch(BATCH)
            .map(lambda x, y: (augment(x, training=True), y), AUTO).prefetch(AUTO))
val_ds = val_raw.map(prep, AUTO).batch(BATCH).cache().prefetch(AUTO)
test_ds = test_raw.map(prep, AUTO).batch(BATCH).cache().prefetch(AUTO)
""")

md("""
## 4) Build the model: transfer learning
We reuse **MobileNetV2**, a CNN already trained on 1.4M everyday images, and add a new classifier head.
- Phase 1: freeze the pre-trained layers and train only the head.
- Phase 2: unfreeze the top layers and fine-tune them with a small learning rate.

MobileNetV2 is small and fast, so it could later run on a phone.
""")

code("""
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)          # pixels 0..255 -> -1..1
base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
base.trainable = False
x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid", name="infected_prob")(x)
model = keras.Model(inputs, outputs, name="MalariaScan")

METRICS = ["accuracy", keras.metrics.AUC(name="auc"),
           keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")]
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=METRICS)
print("Trainable params (phase 1):", sum(int(np.prod(w.shape)) for w in model.trainable_weights))
""")

code("""
# Phase 1: train the new head (~1 min/epoch on a T4 GPU)
early = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=2, restore_best_weights=True)
h1 = model.fit(train_ds, validation_data=val_ds, epochs=5, callbacks=[early])
""")

code("""
# Phase 2: fine-tune the top of MobileNetV2
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
for layer in base.layers:                      # keep BatchNorm frozen for stable fine-tuning
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="binary_crossentropy", metrics=METRICS)
h2 = model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=[early])
""")

code("""
# Training curves (good slide for the presentation)
hist = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for i, m in enumerate(["accuracy", "loss"]):
    ax[i].plot(hist[m], label="train"); ax[i].plot(hist["val_" + m], label="validation")
    ax[i].axvline(len(h1.history["loss"]) - 0.5, ls="--", c="gray", label="start fine-tuning")
    ax[i].set_title(m.capitalize()); ax[i].set_xlabel("epoch"); ax[i].legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); plt.show()
""")

md("""
## 5) Evaluate on the unseen test set
These are the numbers for the presentation.
""")

code("""
y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_prob)
print(f"✅ TEST ACCURACY: {acc*100:.2f}%   |   ROC-AUC: {auc:.4f}   |   test images: {len(y_true)}\\n")
print(classification_report(y_true, y_pred, target_names=["healthy", "infected"], digits=4))

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=["healthy", "infected"]).plot(
    ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title(f"Confusion matrix (accuracy {acc*100:.1f}%)")
fpr, tpr, _ = roc_curve(y_true, y_prob)
ax[1].plot(fpr, tpr, label=f"AUC = {auc:.3f}"); ax[1].plot([0, 1], [0, 1], "--", c="gray")
ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate (recall)")
ax[1].set_title("ROC curve"); ax[1].legend()
plt.tight_layout(); plt.savefig("evaluation.png", dpi=150); plt.show()
""")

md("""
## 6) Explainability: where did the model look? (Grad-CAM)
Doctors need to trust the AI. Grad-CAM highlights the region of the cell that drove the decision.
For infected cells it should light up the purple parasite.
""")

code("""
LAST_CONV = "out_relu"
grad_model = keras.Model(model.inputs, [model.get_layer(LAST_CONV).output, model.output])

def gradcam(img_uint8):
    \"\"\"img_uint8: HxWx3 array (0..255). Returns (prob_infected, heatmap 0..1 at IMG_SIZE).\"\"\"
    x = tf.image.resize(tf.cast(img_uint8, tf.float32), (IMG_SIZE, IMG_SIZE))[None]
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x, training=False)
        score = pred[:, 0]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights[0], axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0].numpy()
    return float(pred[0, 0]), cam

def overlay(img_uint8, cam):
    img = tf.image.resize(tf.cast(img_uint8, tf.float32), (IMG_SIZE, IMG_SIZE)).numpy() / 255.0
    heat = plt.cm.jet(cam)[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)

plt.figure(figsize=(12, 5))
for i, (img, lbl) in enumerate(test_raw.take(6)):
    p, cam = gradcam(img.numpy())
    plt.subplot(2, 6, i + 1); plt.imshow(img); plt.axis("off"); plt.title(f"true: {CLASS_NAMES[int(lbl)]}", fontsize=8)
    plt.subplot(2, 6, i + 7); plt.imshow(overlay(img.numpy(), cam)); plt.axis("off"); plt.title(f"P(infected)={p:.2f}", fontsize=8)
plt.tight_layout(); plt.savefig("gradcam.png", dpi=150); plt.show()
""")

md("""
## 7) Save the model and the slide images
""")

code("""
model.save("malariascan.keras")
# Save a few test images to use as demo examples in the app
import os, PIL.Image
os.makedirs("examples", exist_ok=True)
for i, (img, lbl) in enumerate(test_raw.skip(100).take(6)):
    PIL.Image.fromarray(img.numpy()).save(f"examples/{CLASS_NAMES[int(lbl)]}_{i}.png")
print("Saved: malariascan.keras, samples.png, training_curves.png, evaluation.png, gradcam.png, examples/")
# from google.colab import files; files.download("malariascan.keras")   # uncomment to download
""")

md("""
## 8) The app: a web page anyone can use
Upload a blood-cell image and get the result plus a heatmap.
`share=True` gives a **public link** (valid 72 hours) that you can open on a phone or show the judges.
""")

code("""
import gradio as gr, glob

def predict(image):
    if image is None:
        return None, None, "Please upload a blood-cell image."
    p, cam = gradcam(np.array(image)[..., :3])
    label = {"🦠 Infected / مصاب": p, "✅ Healthy / سليم": 1 - p}
    if p >= 0.5:
        advice = (f"**Result: likely INFECTED ({p*100:.1f}%)**\\n\\n"
                  "➡️ Confirm with a lab technician and start the malaria treatment protocol.\\n\\n"
                  f"**النتيجة: مصاب على الأرجح ({p*100:.1f}%)**: يرجى التأكيد من فني المختبر")
    else:
        advice = (f"**Result: likely HEALTHY ({(1-p)*100:.1f}%)**\\n\\n"
                  "If symptoms persist (fever, chills), test additional cells.\\n\\n"
                  f"**النتيجة: سليم على الأرجح ({(1-p)*100:.1f}%)**")
    advice += "\\n\\n_⚠️ Screening aid only, not a medical diagnosis._"
    return label, overlay(np.array(image)[..., :3], cam), advice

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Blood cell image / صورة خلية الدم"),
    outputs=[gr.Label(num_top_classes=2, label="Prediction / التنبؤ"),
             gr.Image(label="Where the AI looked (Grad-CAM)"),
             gr.Markdown()],
    examples=sorted(glob.glob("examples/*.png")),
    title="🦟 MalariaScan: AI Malaria Screening",
    description=f"Upload a microscope image of a single blood cell. Model: MobileNetV2 transfer learning "
                f"| Test accuracy: **{acc*100:.1f}%** | ROC-AUC: **{auc:.3f}**",
)
demo.launch(share=True, debug=False)
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

# Colab expects source as a list of lines
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]

with open("MalariaScan.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Wrote MalariaScan.ipynb with", len(cells), "cells")
