"""Generates AEye.ipynb (Google Colab notebook). Run: python build_aeye_notebook.py"""
import json
import os as _os

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


md("""
# AEye: anemia screening from a photo of the eye, no needle needed

**Problem:** WHO estimates anemia affects 40% of children aged 6–59 months, 37% of pregnant women and 30% of women aged 15–49.
Diagnosis needs a blood test (needle, lab, cost), which is often unavailable in rural clinics.

**Idea:** Doctors check for anemia by pulling down the lower eyelid: a **pale conjunctiva** (inner eyelid) is a classic sign.
We train AI to make that check objective from a **phone photo**.

| | |
|---|---|
| **Dataset** | Eyes-Defy-Anemia (Italy + India): conjunctiva photos + lab hemoglobin (Hb), age and sex per patient |
| **Label** | Anemic if Hb below the WHO threshold: **< 12 g/dL for women, < 13 g/dL for men** (11 for children 6–59 months) |
| **AI task** | Supervised **binary image classification** (+ bonus: Hb **regression**) |
| **Models compared** | ① Color features + Logistic Regression ② CNN features (MobileNetV2) + Logistic Regression ③ Fine-tuned CNN |
| **Metrics** | Accuracy, sensitivity, specificity, F1, ROC-AUC, 5-fold cross-validation |

> ⚙️ **Runtime → Change runtime type → T4 GPU**, then run the cells in order.
""")

code("""
# 1) Setup
!pip install -q gradio openpyxl xlrd kagglehub

import os, re, glob, zipfile, shutil, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, mean_absolute_error)
from skimage.color import rgb2lab, rgb2hsv
warnings.filterwarnings("ignore")

# ---------------- CONFIG (change only if the auto-detection below needs help) ----------------
DATA_SOURCE = "kaggle"       # "kaggle" = download automatically | "upload" = upload a .zip yourself
KAGGLE_DATASET = "harshwardhanfartale/eyes-defy-anemia"
HF_SPACE_NAME = "AEye"  # name of the public web app on Hugging Face (step 13)
DATA_DIR = "data"            # where the dataset gets extracted
HB_THRESHOLD = None          # None = WHO by sex (women 12, men 13, unknown 12). Set 11.0 for a children-only dataset
IMAGE_PATH_FILTER = ""       # e.g. "roi" to use only paths containing "roi" (if the zip has original + cropped versions)
INCLUDE_AUGMENTED_IN_TRAIN = False  # if the dataset ships augmented copies (e.g. "Anemic-001 (3).png"): False = originals only
HB_COLUMN = None             # force the hemoglobin column name, e.g. "Hb_level"
ID_COLUMN = None             # force the image-ID column name, e.g. "IMAGE_ID"
IMG_SIZE = 224
EPOCHS_HEAD, EPOCHS_FINE = 15, 15
WEIGHTS = "imagenet"
SEED = 42
# ----------------------------------------------------------------------------------------------
tf.keras.utils.set_random_seed(SEED)
print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
""")

md("""
## 2) Get the dataset
**Default:** the next cell downloads **Eyes-Defy-Anemia** from Kaggle automatically.

If the automatic download fails:
1. Open **https://www.kaggle.com/datasets/harshwardhanfartale/eyes-defy-anemia** (free Kaggle account), click **Download**, and you get a `.zip`
2. In the CONFIG cell set `DATA_SOURCE = "upload"`, run it again, then run the next cell and upload the zip

Any other anemia image dataset works the same way (upload its zip): labels come from a spreadsheet with an Hb column, or from folders named *Anemic* / *Non-anemic*.
""")

code("""
def extract_all(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    # extract nested zips too
    for inner in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(inner) as z:
                z.extractall(os.path.splitext(inner)[0])
            os.remove(inner)
        except zipfile.BadZipFile:
            pass

DATASET_LABEL = KAGGLE_DATASET if DATA_SOURCE == "kaggle" else "uploaded dataset"
if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
    os.makedirs(DATA_DIR, exist_ok=True)
    if DATA_SOURCE == "kaggle":
        try:
            import kagglehub
            src = kagglehub.dataset_download(KAGGLE_DATASET)
            shutil.copytree(src, DATA_DIR, dirs_exist_ok=True)
            for z in glob.glob(os.path.join(DATA_DIR, "**", "*.zip"), recursive=True):
                extract_all(z, os.path.splitext(z)[0]); os.remove(z)
        except Exception as e:
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            raise RuntimeError(f"Kaggle download failed ({e}). Download the zip from the Kaggle page, "
                               "set DATA_SOURCE = 'upload' in the CONFIG cell, and run again.")
    else:
        zips = glob.glob("*.zip") + glob.glob("/content/*.zip")
        if not zips:
            from google.colab import files
            zips = list(files.upload().keys())
        DATASET_LABEL = ", ".join(os.path.splitext(os.path.basename(z))[0] for z in zips)
        for z in zips:
            if not zipfile.is_zipfile(z):
                raise RuntimeError(f"'{z}' is not a valid zip file: it may be corrupted or only partly "
                                   "downloaded/uploaded. Download it again and re-upload.")
            print("Extracting", z)
            extract_all(z, DATA_DIR)
print("Dataset ready. Top-level contents:", os.listdir(DATA_DIR))
""")

md("""
## 3) Auto-detect images and hemoglobin labels
The code finds every image and every spreadsheet, finds the **hemoglobin column** and the **image-ID column**,
and matches each photo to its lab Hb value. It prints what it found, so check the summary.
""")

code("""
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
TAB_EXT = (".xlsx", ".xls", ".csv")

def norm(s):
    s = str(s).strip().lower()
    s = re.sub(r"\\.(jpe?g|png|bmp|tiff?)$", "", s)
    return re.sub(r"[\\s\\-]+", "_", s)

def digits(s):
    d = "".join(re.findall(r"\\d+", str(s)))
    return d.lstrip("0") or ("0" if d else "")

all_files = [p for p in glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True) if os.path.isfile(p)]
images = [p for p in all_files if p.lower().endswith(IMG_EXT) and "__macosx" not in p.lower()]
if IMAGE_PATH_FILTER:
    images = [p for p in images if IMAGE_PATH_FILTER.lower() in p.lower()]
else:
    # Eyes-Defy-Anemia ships each photo + hand-segmented crops; use the palpebral-conjunctiva crop
    palp = [p for p in images if re.search(r"(?<!forniceal)_palpebral\\.(png|jpe?g)$", os.path.basename(p).lower())]
    if len(palp) > 20:
        print(f"Using the {len(palp)} segmented palpebral-conjunctiva crops (one per eye photo)")
        images = palp
tables_paths = [p for p in all_files if p.lower().endswith(TAB_EXT) and "__macosx" not in p.lower()]
print(f"Found {len(images)} images and {len(tables_paths)} spreadsheet(s): {[os.path.basename(t) for t in tables_paths]}")
print("Image folders:", pd.Series([os.path.relpath(os.path.dirname(p), DATA_DIR) for p in images]).value_counts().head(10).to_dict())

def read_tables(path):
    try:
        if path.lower().endswith(".csv"):
            return [pd.read_csv(path)]
        return list(pd.read_excel(path, sheet_name=None).values())
    except Exception as e:
        print("  could not read", path, e); return []

def find_hb_col(df):
    if HB_COLUMN and HB_COLUMN in df.columns:
        return HB_COLUMN
    for c in df.columns:
        name = str(c).lower().replace(" ", "")
        if any(k in name for k in ["hb", "hgb", "haemoglobin", "hemoglobin"]):
            v = pd.to_numeric(df[c], errors="coerce")
            if v.notna().mean() > 0.5 and v.between(2, 25).mean() > 0.5:
                return c
    return None

img_keys = {
    "stem": [norm(os.path.basename(p)) for p in images],
    "stem_digits": [digits(os.path.basename(p).rsplit(".", 1)[0]) for p in images],
    "folder": [norm(os.path.basename(os.path.dirname(p))) for p in images],
    "folder_digits": [digits(os.path.basename(os.path.dirname(p))) for p in images],
}

def find_sex_col(df):
    for c in df.columns:
        if any(k in str(c).lower() for k in ["gender", "sex"]):
            return c
    return None

def parse_sex(v):
    s = str(v).strip().lower()
    return "F" if s[:1] in ("f", "w", "d") else ("M" if s[:1] in ("m", "u") else None)   # d/u = donna/uomo (Italian)

def threshold_for(sex):
    if HB_THRESHOLD is not None: return HB_THRESHOLD
    return 13.0 if sex == "M" else 12.0      # WHO: men 13, non-pregnant women 12 (unknown -> 12)

hb_of, sex_of, uid_of = [np.nan] * len(images), [None] * len(images), [None] * len(images)
rel_parts = [norm(os.path.relpath(p, DATA_DIR)).split("/") for p in images]
for tp in tables_paths:
    # a spreadsheet only labels images in its own folder; "India.xlsx" only images under an "India" folder
    tdir = os.path.dirname(tp)
    scope = [j for j, p in enumerate(images) if p.startswith(tdir + os.sep)]
    tstem = norm(os.path.splitext(os.path.basename(tp))[0])
    narrowed = [j for j in scope if tstem in rel_parts[j]]
    scope = narrowed or scope
    for ti, df in enumerate(read_tables(tp)):
        hb_col = find_hb_col(df)
        free = [j for j in scope if np.isnan(hb_of[j])]
        if hb_col is None or not free:
            continue
        hb = pd.to_numeric(df[hb_col], errors="coerce")
        sex_col = find_sex_col(df)
        cand_cols = [ID_COLUMN] if ID_COLUMN in df.columns else [c for c in df.columns if c != hb_col]
        best = (0, None, None, None)
        for c in cand_cols:
            for row_fn_name, row_fn in [("norm", norm), ("digits", digits)]:
                keys = df[c].map(row_fn)
                dup = keys.duplicated(keep=False)
                kmap = {k: i for i, k in keys[~dup & hb.notna()].items() if k}
                for ik, ivals in img_keys.items():
                    if (row_fn_name == "digits") != ik.endswith("digits"): continue
                    rate = np.mean([ivals[j] in kmap for j in free])
                    if rate > best[0]:
                        best = (rate, c, ik, kmap)
        rate, c, ik, kmap = best
        if rate == 0:
            continue
        print(f"  {os.path.relpath(tp, DATA_DIR)} (sheet {ti}): Hb column = '{hb_col}', ID column = '{c}'"
              f"{', sex column = ' + repr(sex_col) if sex_col else ''}: matched {rate*100:.0f}% of {len(free)} images")
        for j in free:
            i = kmap.get(img_keys[ik][j])
            if i is not None:
                hb_of[j], uid_of[j] = float(hb[i]), f"{tp}:{ti}:{i}"
                sex_of[j] = parse_sex(df[sex_col][i]) if sex_col else None

rows = []
for j, p in enumerate(images):
    hb_val, uid = hb_of[j], uid_of[j]
    label = np.nan
    if not np.isnan(hb_val):
        label = int(hb_val < threshold_for(sex_of[j]))
    else:   # fallback: label in the FILE name ("Anemic-001.png" / "Non-anemic-001.png"), else in a folder name
        for part in [norm(os.path.basename(p))] + rel_parts[j][:-1][::-1]:
            if re.search(r"non[_ ]?an(a)?emi|normal|healthy", part): label = 0; break
            if re.search(r"(^|[_ ])an(a)?emic", part) or re.fullmatch(r"an(a)?emi[ac]?", part): label = 1; break
    rows.append({"path": p, "hb": hb_val, "sex": sex_of[j], "label": label,
                 "group": uid or norm(os.path.relpath(p, DATA_DIR))})

df = pd.DataFrame(rows).dropna(subset=["label"]).reset_index(drop=True)
df["label"] = df["label"].astype(int)
df["is_original"] = True

# Augmented copies ("Anemic-001 (3).png", "Anemic-001FV (2).png") belong to the same original photo ("Anemic-001.png").
# Group them together so copies of one photo never sit in both training and test (that would inflate accuracy).
if len(df) and df.hb.isna().all():
    stems = df.path.map(lambda p: os.path.splitext(os.path.basename(p))[0].strip())
    m = stems.str.extract(r"^(.*?\\d+)([A-Za-z]*)\\s*(\\(\\d+\\))?$")
    orig_id = m[0].fillna(stems)
    if orig_id.duplicated(keep=False).mean() > 0.3:
        df["group"] = df.path.map(lambda p: os.path.dirname(p)) + "/" + orig_id.str.lower()
        df["is_original"] = (m[1].fillna("") == "") & m[2].isna() & m[0].notna()
        print(f"Augmented copies detected: {df.is_original.sum()} original photos, "
              f"{(~df.is_original).sum()} copies, grouped by original photo")
print(f"\\n✅ Usable labelled images: {len(df)} of {len(images)}  |  with Hb value: {df.hb.notna().sum()}")
_o = df[df.is_original]
print("Class balance (original photos):", _o.label.map({1: "anemic", 0: "non-anemic"}).value_counts().to_dict())
print(f"Majority-class baseline accuracy: {max(_o.label.mean(), 1-_o.label.mean())*100:.1f}%  (our model must beat this)")
def readable(p):
    try:
        with Image.open(p) as im:
            im.load()
        return True
    except Exception:
        return False
df_all = df.copy()                                   # step 11b tries to recover the unreadable ones
_ok = df.path.map(readable)
if (~_ok).any():
    print(f"⚠️ {int((~_ok).sum())} image files cannot be opened; skipped for now, step 11b tries to recover them")
    df = df[_ok].reset_index(drop=True)
assert len(df) > 50, "Labels not found automatically: set HB_COLUMN / ID_COLUMN in the CONFIG cell (see printout above)."
""")

code("""
def prepare(img):
    \"\"\"Standardize one photo: background -> pure black, crop to the tissue, pad to a square (no stretching), resize.
    Works for segmented crops on a flat/transparent background AND for normal photos (then nothing is masked).\"\"\"
    img = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img).astype("uint8"))
    mask = None
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = np.asarray(img.convert("RGBA")).astype("float32")
        if (rgba[..., 3] < 250).mean() > 0.01:                  # real transparency: use it
            x = rgba[..., :3] * (rgba[..., 3:4] / 255.0)
            mask = rgba[..., 3] > 10
        else:                                                   # fully opaque: treat like a normal image
            img = img.convert("RGB")
    if mask is None:
        x = np.asarray(img.convert("RGB")).astype("float32")
        k = max(2, min(x.shape[:2]) // 20)
        corners = np.concatenate([c.reshape(-1, 3) for c in (x[:k, :k], x[:k, -k:], x[-k:, :k], x[-k:, -k:])])
        bg = np.median(corners, 0)
        if corners.std(0).max() < 12 and (bg.max() < 60 or bg.min() > 230):   # flat dark/white background => segmented
            mask = np.abs(x - bg).max(-1) > 25
        else:
            mask = np.ones(x.shape[:2], bool)
    if mask.mean() < 0.01:
        mask = np.ones(x.shape[:2], bool)
    x[~mask] = 0
    ys, xs = np.where(mask)
    x = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = x.shape[:2]; side = max(h, w)
    canvas = np.zeros((side, side, 3), "float32")
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = x
    return np.asarray(Image.fromarray(canvas.clip(0, 255).astype("uint8")).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))

# Look at the data (after standardization). Unreadable files are skipped, never crash the notebook.
fig, ax = plt.subplots(2, 6, figsize=(14, 5))
for row, lab in enumerate([1, 0]):
    k = 0
    for _, r in df[df.label == lab].sample(frac=1, random_state=SEED).iterrows():
        if k >= 6:
            break
        try:
            shown = prepare(Image.open(r.path))
        except Exception as e:
            print(f"⚠️ Skipping unreadable image {r.path}: {e}")
            continue
        ax[row, k].imshow(shown); ax[row, k].axis("off")
        hb_txt = f"Hb {r.hb:.1f}" if not np.isnan(r.hb) else ""
        ax[row, k].set_title(f"{'ANEMIC' if lab else 'normal'} {hb_txt}", color="red" if lab else "green", fontsize=9)
        k += 1
    for j in range(k, 6):
        ax[row, j].axis("off")
plt.suptitle("Conjunctiva photos: anemic (top) vs non-anemic (bottom)"); plt.tight_layout()
plt.savefig("samples.png", dpi=150); plt.show()
if df.hb.notna().any():
    plt.figure(figsize=(6, 3)); plt.hist(df.hb.dropna(), bins=30)
    if HB_THRESHOLD is not None:
        plt.axvline(HB_THRESHOLD, c="r", ls="--", label=f"WHO threshold {HB_THRESHOLD} g/dL")
    else:
        plt.axvline(12, c="r", ls="--", label="WHO threshold women 12 g/dL")
        plt.axvline(13, c="darkred", ls=":", label="WHO threshold men 13 g/dL")
    plt.xlabel("Hemoglobin (g/dL)"); plt.legend(); plt.tight_layout(); plt.savefig("hb_distribution.png", dpi=150); plt.show()
""")

md("""
## 4) Train / validation / test split, **by patient**
If the same child has several photos, all of them go into the same split, so the model is never tested on a child it has already seen.
""")

code("""
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
trval_idx, test_idx = next(sgk.split(df, df.label, df.group))
trval = df.iloc[trval_idx].reset_index(drop=True); test = df.iloc[test_idx].reset_index(drop=True)
sgk2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
tr_idx, val_idx = next(sgk2.split(trval, trval.label, trval.group))
train = trval.iloc[tr_idx].reset_index(drop=True); val = trval.iloc[val_idx].reset_index(drop=True)
# Validation and test use ORIGINAL photos only; training optionally adds the dataset's augmented copies
val, test = val[val.is_original].reset_index(drop=True), test[test.is_original].reset_index(drop=True)
if not INCLUDE_AUGMENTED_IN_TRAIN:
    train = train[train.is_original].reset_index(drop=True)
assert not set(train.group) & set(test.group), "leak: same photo in train and test"
print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}  (test is never used for training or model choice)")

def load(frame):
    \"\"\"Load and standardize every image of a split. A file that cannot be opened is skipped (with a warning),
    and its row is dropped too, so images, labels and the table always stay aligned.\"\"\"
    imgs, keep = [], []
    for i, p in enumerate(frame.path):
        try:
            imgs.append(prepare(Image.open(p))); keep.append(i)
        except Exception as e:
            print(f"⚠️ Skipping unreadable image {p}: {e}")
    return np.stack(imgs).astype("uint8"), frame.iloc[keep].reset_index(drop=True)
(X_tr, train), (X_val, val), (X_te, test) = load(train), load(val), load(test)
y_tr, y_val, y_te = train.label.values, val.label.values, test.label.values
print(f"Loaded: train {len(X_tr)} | val {len(X_val)} | test {len(X_te)}")
""")

md("""
## 5) Model ①: color features + Logistic Regression (the medical baseline)
This is what a doctor's eye does: measure **how red vs. pale** the conjunctiva is. Features are color statistics in RGB, HSV and
CIE-Lab space, plus the **erythema index** (a redness score used in published anemia research).
Colors are measured **only on tissue pixels**; the black background is ignored, so crop size does not matter.
""")

code("""
def color_features(imgs):
    feats = []
    for im in imgs:
        x = im.astype("float32") / 255.0
        tissue = x.max(-1) > 0.03                       # ignore the black background
        if tissue.sum() < 50: tissue = np.ones(x.shape[:2], bool)
        x = x[tissue][:, None, :]                       # (N, 1, 3) tissue pixels only
        lab, hsv = rgb2lab(x), rgb2hsv(x)
        r, g = x[..., 0] + 1e-3, x[..., 1] + 1e-3
        ei = np.log(r) - np.log(g)                       # erythema (redness) index
        f = []
        for arr in (x, hsv, lab):
            f += list(arr.reshape(-1, 3).mean(0)) + list(arr.reshape(-1, 3).std(0))
        f += [ei.mean(), ei.std(), np.percentile(ei, 75), (lab[..., 1] > 20).mean()]
        feats.append(f)
    return np.array(feats)

F_tr, F_val, F_te = color_features(X_tr), color_features(X_val), color_features(X_te)
model_color = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
model_color.fit(F_tr, y_tr)
print(f"① Color + LR, validation accuracy: {accuracy_score(y_val, model_color.predict(F_val))*100:.1f}%")
""")

md("""
## 6) Model ②: deep features (MobileNetV2) + Logistic Regression
A CNN pre-trained on 1.4M images turns each photo into 1,280 numbers that describe texture, blood vessels and color.
A simple classifier on top works well with **small datasets** like ours (~700 images).
**Bonus:** the same features also **estimate the hemoglobin value** (regression).
""")

code("""
inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
cnn = keras.applications.MobileNetV2(include_top=False, weights=WEIGHTS, input_tensor=x, pooling="avg")
embedder = keras.Model(inp, cnn.output)
embed = lambda X: embedder.predict(X.astype("float32"), batch_size=32, verbose=0)
E_tr, E_val, E_te = embed(X_tr), embed(X_val), embed(X_te)

model_deep = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05, class_weight="balanced"))
model_deep.fit(E_tr, y_tr)
print(f"② CNN features + LR, validation accuracy: {accuracy_score(y_val, model_deep.predict(E_val))*100:.1f}%")

hb_model = None
if train.hb.notna().sum() > 30:
    m = train.hb.notna().values
    hb_model = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(np.hstack([E_tr, F_tr])[m], train.hb.values[m])
    mt = test.hb.notna().values
    hb_pred = hb_model.predict(np.hstack([E_te, F_te])[mt])
    print(f"Bonus, Hb regression on test: mean absolute error = {mean_absolute_error(test.hb.values[mt], hb_pred):.2f} g/dL")
""")

md("""
## 7) Model ③: fine-tuned CNN with data augmentation
Augmentation: flips, small rotations and zoom, and slight brightness changes.
⚠️ **No hue or saturation changes:** the color *is* the medical signal, and changing it would destroy the information we need.
""")

code("""
augment = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
                            layers.RandomZoom(0.1), layers.RandomBrightness(0.1, value_range=(0, 255))])
inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
x = augment(inp)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
base = keras.applications.MobileNetV2(include_top=False, weights=WEIGHTS, input_tensor=x)
base.trainable = False
h = layers.GlobalAveragePooling2D()(base.output)
h = layers.Dropout(0.4)(h)
out = layers.Dense(1, activation="sigmoid")(h)
model_cnn = keras.Model(inp, out)

cw = {0: len(y_tr) / (2 * (y_tr == 0).sum()), 1: len(y_tr) / (2 * (y_tr == 1).sum())}
stop = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True)
model_cnn.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
h1 = model_cnn.fit(X_tr.astype("float32"), y_tr, validation_data=(X_val.astype("float32"), y_val),
                   epochs=EPOCHS_HEAD, batch_size=32, class_weight=cw, callbacks=[stop], verbose=2)

base.trainable = True
for l in base.layers[:-30]: l.trainable = False
for l in base.layers:
    if isinstance(l, layers.BatchNormalization): l.trainable = False
model_cnn.compile(keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=["accuracy", keras.metrics.AUC(name="auc")])
h2 = model_cnn.fit(X_tr.astype("float32"), y_tr, validation_data=(X_val.astype("float32"), y_val),
                   epochs=EPOCHS_FINE, batch_size=32, class_weight=cw, callbacks=[stop], verbose=2)
cnn_prob = lambda X: model_cnn.predict(X.astype("float32"), verbose=0).ravel()
print(f"③ Fine-tuned CNN, validation accuracy: {accuracy_score(y_val, cnn_prob(X_val) >= 0.5)*100:.1f}%")
""")

md("""
## 8) Final results on the unseen **test set** (these go in the presentation)
The model is **chosen by 5-fold cross-validation** (grouped by patient), then reported once on the test set.
""")

code("""
probs_test = {"① Color + LogReg": model_color.predict_proba(F_te)[:, 1],
              "② CNN features + LogReg": model_deep.predict_proba(E_te)[:, 1],
              "③ Fine-tuned CNN": cnn_prob(X_te)}
probs_val = {"① Color + LogReg": model_color.predict_proba(F_val)[:, 1],
             "② CNN features + LogReg": model_deep.predict_proba(E_val)[:, 1],
             "③ Fine-tuned CNN": cnn_prob(X_val)}

def metrics(y, p):
    yp = (p >= 0.5).astype(int); tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, yp), "Sensitivity (anemic caught)": tp / max(tp + fn, 1),
            "Specificity": tn / max(tn + fp, 1), "F1": f1_score(y, yp), "ROC-AUC": roc_auc_score(y, p)}

results = pd.DataFrame({k: metrics(y_te, v) for k, v in probs_test.items()}).T
results["Val accuracy"] = [accuracy_score(y_val, v >= 0.5) for v in probs_val.values()]

# Model choice by 5-fold cross-validation (grouped by patient) on train+val, NOT by the small validation set:
# with ~20 validation photos one photo moves accuracy by ~5 points, so the validation winner is mostly luck.
# (Our first run picked the fine-tuned CNN on validation; on the test set it caught only 36% of anemic cases.)
F_all, E_all = np.vstack([F_tr, F_val]), np.vstack([E_tr, E_val]); y_all = np.concatenate([y_tr, y_val])
g_all = pd.concat([train.group, val.group]).values
o_all = np.concatenate([train.is_original.values, val.is_original.values])     # CV on original photos only
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = {}
for name, mdl, X in [("① Color + LogReg", model_color, F_all), ("② CNN features + LogReg", model_deep, E_all)]:
    s = cross_val_score(mdl, X[o_all], y_all[o_all], cv=cv, groups=g_all[o_all], scoring="accuracy")
    cv_scores[name] = {"mean": float(s.mean()), "std": float(s.std())}
    print(f"5-fold CV {name}: {s.mean()*100:.1f}% ± {s.std()*100:.1f}%")
# The fine-tuned CNN takes minutes per training, so it is not cross-validated and is not a candidate.
results["5-fold CV"] = [cv_scores[k]["mean"] if k in cv_scores else np.nan for k in results.index]
BEST = max(cv_scores, key=lambda k: cv_scores[k]["mean"])   # chosen by CROSS-VALIDATION, reported once on TEST
display((results * 100).round(1).style.highlight_max(axis=0, color="#c6efce"))
print(f"\\n🏆 Selected model (best 5-fold cross-validation): {BEST}  "
      f"({cv_scores[BEST]['mean']*100:.1f}% ± {cv_scores[BEST]['std']*100:.1f})")
print(f"✅ TEST ACCURACY: {results.loc[BEST, 'Accuracy']*100:.1f}%  |  sensitivity: "
      f"{results.loc[BEST, 'Sensitivity (anemic caught)']*100:.1f}%  |  ROC-AUC: {results.loc[BEST, 'ROC-AUC']:.3f}  "
      f"|  baseline (always guess majority): {max(y_te.mean(), 1-y_te.mean())*100:.1f}%")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
(results[["Accuracy", "Sensitivity (anemic caught)", "Specificity", "ROC-AUC"]] * 100).plot.bar(ax=ax[0], rot=0)
ax[0].set_ylim(0, 100); ax[0].set_title("Model comparison (test set, %)"); ax[0].legend(fontsize=7, loc="lower right")
ConfusionMatrixDisplay(confusion_matrix(y_te, probs_test[BEST] >= 0.5), display_labels=["normal", "anemic"]).plot(
    ax=ax[1], cmap="Reds", colorbar=False)
ax[1].set_title(f"{BEST}: confusion matrix")
for k, v in probs_test.items():
    fpr, tpr, _ = roc_curve(y_te, v); ax[2].plot(fpr, tpr, label=f"{k} (AUC {roc_auc_score(y_te, v):.2f})")
ax[2].plot([0, 1], [0, 1], "--", c="gray"); ax[2].set_xlabel("False positive rate"); ax[2].set_ylabel("Sensitivity")
ax[2].set_title("ROC curves"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("evaluation.png", dpi=150); plt.show()
""")

md("""
## 9) Explainability: where does the CNN look? (Grad-CAM)
For a trustworthy model, the heatmap should focus on the **conjunctiva tissue**, not the eyelashes or background.
""")

code("""
last_conv = [l.name for l in model_cnn.layers if l.name == "out_relu"][0]
grad_model = keras.Model(model_cnn.inputs, [model_cnn.get_layer(last_conv).output, model_cnn.output])

def gradcam(img_uint8):
    x = tf.convert_to_tensor(img_uint8[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x, training=False); score = pred[:, 0]
    w = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w[0], -1)); cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0].numpy()

def overlay(img_uint8, cam):
    return np.clip(0.6 * img_uint8 / 255.0 + 0.4 * plt.cm.jet(cam)[..., :3], 0, 1)

plt.figure(figsize=(14, 5))
for i in range(min(6, len(X_te))):
    plt.subplot(2, 6, i + 1); plt.imshow(X_te[i]); plt.axis("off")
    plt.title(f"{'anemic' if y_te[i] else 'normal'}" + (f" Hb {test.hb[i]:.1f}" if not np.isnan(test.hb[i]) else ""), fontsize=8)
    plt.subplot(2, 6, i + 7); plt.imshow(overlay(X_te[i], gradcam(X_te[i]))); plt.axis("off")
plt.tight_layout(); plt.savefig("gradcam.png", dpi=150); plt.show()
""")

code("""
# 10) Save models + demo examples (everything the web app needs)
import json
os.makedirs("examples", exist_ok=True)
model_cnn.save("anemiaeye_cnn.keras")
embedder.save("anemiaeye_embedder.keras")

def linear_to_json(pipe):
    \"\"\"StandardScaler + LogisticRegression/Ridge as plain numbers, so the app needs no scikit-learn pickle.\"\"\"
    sc, lin = pipe.steps[0][1], pipe.steps[-1][1]
    return {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": np.atleast_2d(lin.coef_).tolist(), "intercept": np.atleast_1d(lin.intercept_).tolist()}

json.dump({"color": linear_to_json(model_color), "deep": linear_to_json(model_deep),
           "hb": linear_to_json(hb_model) if hb_model is not None else None}, open("linear_models.json", "w"))
json.dump({"img_size": IMG_SIZE, "best_model": BEST, "hb_threshold": HB_THRESHOLD,
           "n_photos": int(df.is_original.sum()), "dataset": DATASET_LABEL,
           "metrics": {k: float(v) for k, v in results.loc[BEST].items() if pd.notna(v)}, "cv": cv_scores},
          open("config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for i in range(min(6, len(test))):
    tag = "anemic" if y_te[i] else "normal"
    Image.fromarray(X_te[i]).save(f"examples/{tag}_{i}.png")
print("Saved models, slide images (samples.png, hb_distribution.png, evaluation.png, gradcam.png) and examples/")
""")

md("""
## 11) Auto-crop for live photos (MediaPipe + color segmentation)
The training images are **tight crops of the pink inner eyelid** on a plain background. A live phone photo shows the whole eye and face,
so before predicting we turn it into the same kind of crop:
1. **MediaPipe Face Landmarker** finds the face and the **lower eyelid**, and we crop the area just below it (where the pink tissue shows when the lid is pulled down).
2. **Color segmentation** keeps only the reddest connected region (Otsu threshold on the Lab redness channel, then on hue and lightness to drop orange skin, shadows and eyelashes) and blacks out the rest. Then only the **outer crescent** (the inner surface of the lid, not the fold toward the eyeball) is kept, the outline is smoothed and light reflections are filled in, so the crop looks like the hand-made dataset crops.
3. **Fallbacks:** no full face (close-up or partial face) → find the **iris** (darkest round blob) and search just below it;
   nothing found → segment the whole photo; segmentation unsure → use the crop as it is.
Images that are already cropped (flat or transparent background, like the dataset) are left untouched.
""")

code("""
!pip install -q mediapipe
import urllib.request
from scipy import ndimage
from skimage.filters import threshold_otsu

landmarker = None
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    FL_PATH = "face_landmarker.task"
    if not os.path.exists(FL_PATH):
        urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                                   "face_landmarker/float16/1/face_landmarker.task", FL_PATH)
    landmarker = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FL_PATH), num_faces=1))
    print("✅ MediaPipe face landmarker ready")
except Exception as e:
    print("⚠️ MediaPipe unavailable, auto-crop will use color segmentation only:", e)

LOWER_LID = {"right eye": [33, 7, 163, 144, 145, 153, 154, 155, 133],      # face-mesh landmark ids
             "left eye": [362, 382, 381, 380, 374, 373, 390, 249, 263]}

def is_segmented(image):
    \"\"\"True for dataset-style crops: transparent or flat (uniform) background.\"\"\"
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] == 4 and (a[..., 3] < 250).mean() > 0.05:
        return True
    x = a[..., :3].astype("float32"); k = max(2, min(x.shape[:2]) // 20)
    corners = np.concatenate([c.reshape(-1, 3) for c in (x[:k, :k], x[:k, -k:], x[-k:, :k], x[-k:, -k:])])
    bg = np.median(corners, 0)
    return corners.std(0).max() < 12 and (bg.max() < 60 or bg.min() > 230)   # flat near-black/white background

def lower_lid_box(rgb):
    if landmarker is None:
        return None
    h, w = rgb.shape[:2]
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]; best = None
    for name, idx in LOWER_LID.items():
        pts = np.array([[lm[i].x * w, lm[i].y * h] for i in idx])
        x0, x1 = pts[:, 0].min(), pts[:, 0].max(); ew = x1 - x0
        box = (int(max(0, x0 - 0.15 * ew)), int(max(0, pts[:, 1].min() - 0.05 * ew)),
               int(min(w, x1 + 0.15 * ew)), int(min(h, pts[:, 1].max() + 0.6 * ew)))
        if best is None or ew > best[0]:
            best = (ew, box)                                  # the bigger (closer) eye
    return best[1]

def find_iris(rgb):
    \"\"\"Find the iris (darkest large round blob) in a photo where MediaPipe sees no face (partial face / close-up).
    Returns (cx, cy, r) in pixels, or None.\"\"\"
    h, w = rgb.shape[:2]; s = 400 / max(h, w)
    small = np.asarray(Image.fromarray(rgb).resize((max(1, int(w * s)), max(1, int(h * s)))))
    L = rgb2lab(small / 255.0)[..., 0]
    dark = ndimage.binary_opening(L < np.percentile(L, 8), structure=np.ones((7, 7)))   # opening removes thin lashes/brows
    lbl, n = ndimage.label(dark); best = None
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lbl == i)
        if len(ys) < 150:
            continue
        bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
        score = len(ys) * (len(ys) / (bh * bw)) * (min(bh, bw) / max(bh, bw))   # big, filled and round
        if best is None or score > best[0]:
            best = (score, xs.mean() / s, ys.mean() / s, max(bh, bw) / 2 / s)
    if best is None or not 0.03 * min(h, w) < best[3] < 0.45 * min(h, w):
        return None
    return best[1:]


def palpebral_band(m, keep_from=0.05, keep_to=0.55):
    \"\"\"Keep only the outer crescent of the eyelid band (the inner surface of the lid, like the dataset crops),
    dropping the part that folds back toward the eyeball. Works for tilted photos: the band's main direction is
    found with PCA, and the outer (lid-rim) side is the side the curve bulges toward.\"\"\"
    ys, xs = np.nonzero(m)
    if len(ys) < 200:
        return m
    pts = np.stack([xs, ys], 1).astype("float64"); c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    u, v = (pts - c) @ vt[0], (pts - c) @ vt[1]              # u = along the band, v = across it
    nb = max(10, int((u.max() - u.min()) / 4))
    b = np.clip(((u - u.min()) / (u.max() - u.min() + 1e-9) * nb).astype(int), 0, nb - 1)
    vmin = ndimage.median_filter(np.array([v[b == i].min() if (b == i).any() else np.nan for i in range(nb)]), 5, mode="nearest")
    vmax = ndimage.median_filter(np.array([v[b == i].max() if (b == i).any() else np.nan for i in range(nb)]), 5, mode="nearest")
    mid = (vmin + vmax) / 2; q = max(1, nb // 5)
    bulge = np.nanmean(mid[2 * q:3 * q]) - np.nanmean(np.r_[mid[:q], mid[-q:]])   # >0: band bulges toward +v
    t = vmax[b] - vmin[b]
    if bulge >= 0:
        keep = (v <= vmax[b] - keep_from * t) & (v >= vmax[b] - keep_to * t)
    else:
        keep = (v >= vmin[b] + keep_from * t) & (v <= vmin[b] + keep_to * t)
    out = np.zeros_like(m); out[ys[keep], xs[keep]] = True
    return out if out.sum() > 0.15 * m.sum() else m


def segment_conjunctiva(rgb):
    x = rgb.astype("float32") / 255.0
    lab = rgb2lab(x); L, a = lab[..., 0], lab[..., 1]
    valid = (L > 20) & (L < 97)                               # skip eyelashes/pupil and light reflections
    if valid.sum() < 200:
        return None
    m = valid & (a > threshold_otsu(a[valid]))               # the redder part of the region
    # Skin and fingers are more yellow than the eyelid: b*/a* > 1.1 for skin vs ~0.55-0.75 for conjunctiva.
    # Cut at 1.0 so paler (anemic) tissue is still kept.
    m &= lab[..., 2] < 1.0 * a
    # Second pass on hue: skin/eyelid edge is orange-yellow (hue ~60-75°), conjunctiva is pink-red (~25-40°).
    # Only split when the region really contains two colour groups (gap > 15°), so a clean crop is never cut in half.
    hue = np.degrees(np.arctan2(lab[..., 2], a))
    if m.sum() > 200:
        t = threshold_otsu(hue[m])
        lo, hi = hue[m & (hue < t)], hue[m & (hue >= t)]
        if lo.size and hi.size and hi.mean() - lo.mean() > 15:
            m = m & (hue < t)
    # Third pass on lightness: the shadowed eyelid edge / eyelashes are much darker than the lit conjunctiva.
    if m.sum() > 200:
        t = threshold_otsu(L[m])
        dark, light = L[m & (L < t)], L[m & (L >= t)]
        if dark.size and light.size and light.mean() - dark.mean() > 15:
            m = m & (L >= t)
    m = ndimage.binary_closing(ndimage.binary_opening(m, iterations=2), iterations=3)
    m = ndimage.binary_fill_holes(m)
    lbl, n = ndimage.label(m)
    if n == 0:
        return None
    sizes, reds = ndimage.sum(m, lbl, range(1, n + 1)), ndimage.mean(a, lbl, range(1, n + 1))
    m = lbl == (np.argmax(reds * np.sqrt(sizes)) + 1)        # the reddest sizeable region (not just the biggest)
    if not 0.02 < m.mean() < 0.85:
        return None
    # Make it look like the hand-made dataset crops: smooth outline, no light reflections, softer detail
    from PIL import ImageFilter
    sm = ndimage.gaussian_filter(m.astype(float), sigma=max(2.0, min(m.shape) / 60)) > 0.5
    sm = ndimage.binary_opening(sm, structure=np.ones((5, 5)))
    lbl, n = ndimage.label(sm)
    if n:
        sm = ndimage.binary_erosion(lbl == (np.argmax(ndimage.sum(sm, lbl, range(1, n + 1))) + 1), iterations=2)
    if sm.sum() < 0.5 * m.sum():
        sm = m                                                  # smoothing went wrong: keep the raw mask
    band = palpebral_band(sm)                                   # keep the lid's inner surface only
    if band is not sm:
        band = ndimage.gaussian_filter(band.astype(float), sigma=max(2.0, min(m.shape) / 80)) > 0.5
        sm = band & sm if (band & sm).sum() > 200 else sm
    glare = sm & (L > 82) & (np.hypot(a, lab[..., 2]) < 32)     # shiny white reflections on wet tissue
    glare = ndimage.binary_dilation(glare, iterations=2) & sm
    out = rgb.astype("float32")
    if glare.any() and (sm & ~glare).any():                     # fill reflections with the nearest normal tissue colour
        iy, ix = ndimage.distance_transform_edt(~(sm & ~glare), return_distances=False, return_indices=True)
        out[glare] = out[iy[glare], ix[glare]]
    out = np.asarray(Image.fromarray(out.clip(0, 255).astype("uint8")).filter(
        ImageFilter.GaussianBlur(max(0.8, min(m.shape) / 400)))).copy()
    out[~sm] = 0
    return out

def auto_crop(image):
    \"\"\"Returns (image ready for prepare(), explanation).\"\"\"
    a = np.asarray(image)
    if is_segmented(a):
        return a, "image is already a cropped eyelid"
    im = Image.fromarray(a[..., :3].astype("uint8")); im.thumbnail((1280, 1280))   # phones give huge photos
    rgb = np.asarray(im); notes = []
    try:
        box = lower_lid_box(rgb)
    except Exception as e:
        box = None; notes.append(f"MediaPipe error ({e})")
    if box:
        x0, y0, x1, y1 = box; rgb = rgb[y0:y1, x0:x1]; notes.append("face found → cropped below the lower eyelid")
    else:
        iris = find_iris(rgb)
        if iris:
            cx, cy, r = iris; h, w = rgb.shape[:2]
            rgb = rgb[int(max(0, cy + 0.1 * r)):int(min(h, cy + 3 * r)), int(max(0, cx - 3 * r)):int(min(w, cx + 3 * r))]
            notes.append("no full face → found the iris, searching just below it")
        else:
            notes.append("no face or iris found → using the whole photo")
    seg = segment_conjunctiva(rgb)
    if seg is None:
        notes.append("could not isolate the pink tissue → using the crop as it is"); seg = rgb
    else:
        notes.append("pink tissue isolated")
    return seg, "; ".join(notes)

# Quick self-test on the first test image (already cropped → untouched)
print(auto_crop(np.asarray(Image.open(test.path[0])))[1])
""")

md("""
## 11b) Reliability upgrade
Small datasets give jumpy numbers, so this step makes the model and its evaluation as reliable as the data allows:
1. **Recovers unreadable photos**: tries OpenCV, then the patient's original eye photo through AEye's own auto-crop (step 11).
2. **5 × 5 repeated cross-validation**: every photo is tested 5 times by a model that never saw that patient; results are averaged, with a ± range.
3. **Three candidates**: colour model, MobileNetV2-features model, and their **ensemble** (average of both).
4. **Mirror averaging**: each photo is scored together with its mirror image, during training and in the app.
5. **Picks the most balanced model** (sensitivity and specificity together) and retrains it on all photos for the app.
6. **Clear vs inconclusive**: reports how often the model is confident (risk below 40% or above 60%) and how accurate it is then; the app shows the middle zone as *inconclusive*.
""")

code(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "app", "reliability_cell.py"), encoding="utf-8").read())

md("""
## 12) The web app: screening from a photo
This launches **the same AEye web app** that step 13 publishes, connected to the models you just trained: dark theme,
opening animation, a 4-step photo guide, photo upload or camera, automatic eyelid crop (step 11), a result card with the anemia risk,
an **estimated hemoglobin** scale, the next step to take, and "what the model analyzed". `share=True` creates a public link (valid ~72 h) for phones and judges.
""")

code("""
import gradio as gr

# The web app UI (same code as the published web app, see step 13), using the models in memory
CFG = json.load(open("config.json", encoding="utf-8"))      # written in step 10
HERE = os.getcwd()
UI_PY = r\'\'\'@@UI_PY@@\'\'\'
exec(UI_PY)
demo.launch(share=True, **_launch_kw)
""")


# ---------------------------------------------------------------------------------------------
# Step 13: build the web app (app.py) from app/app_template.py + the notebook's OWN functions,
# so the web app runs exactly the same preprocessing/prediction code as the notebook.
import ast, os as _os
_CORE_NAMES = ["LOWER_LID", "prepare", "color_features", "is_segmented", "lower_lid_box", "find_iris", "palpebral_band", "segment_conjunctiva",
               "auto_crop", "gradcam", "overlay", "predict_prob"]
_found = {}
for _c in cells:
    if _c["cell_type"] != "code":
        continue
    _src = "\n".join(l for l in _c["source"].split("\n") if not l.lstrip().startswith("!"))
    for _node in ast.parse(_src).body:
        _name = _node.name if isinstance(_node, ast.FunctionDef) else (
            _node.targets[0].id if isinstance(_node, ast.Assign) and isinstance(_node.targets[0], ast.Name) else None)
        if _name in _CORE_NAMES:
            assert _name not in _found, f"{_name} defined twice in the notebook"
            _found[_name] = ast.get_source_segment(_src, _node)
_missing = [n for n in _CORE_NAMES if n not in _found]
assert not _missing, f"missing in notebook: {_missing}"
_here = _os.path.dirname(_os.path.abspath(__file__))
_template = open(_os.path.join(_here, "app", "app_template.py"), encoding="utf-8").read()
APP_PY = _template.replace("# @@CORE@@", "\n\n\n".join(_found[n] for n in _CORE_NAMES))
open(_os.path.join(_here, "app", "app.py"), "w", encoding="utf-8").write(APP_PY)
UI_PY = _template.split("# @@UI_START@@")[1].split("# @@UI_END@@")[0]
# Keep the two other copies of the UI in sync with the template: app/ui_section.py and the Colab UI-update cell
open(_os.path.join(_here, "app", "ui_section.py"), "w", encoding="utf-8").write("# @@UI_START@@" + UI_PY + "# @@UI_END@@\n")
_cell_path = _os.path.join(_here, "app", "AEye_UI_update_cell.py")
_cell_head = open(_cell_path, encoding="utf-8").read().split("# ---- AEye UI ----")[0]
open(_cell_path, "w", encoding="utf-8").write(_cell_head + "# ---- AEye UI ----\n" + UI_PY.rstrip("\n") + "\n\ndemo.launch(share=True, **_launch_kw)\n")
assert "\'\'\'" not in UI_PY
for _c in cells:
    if "@@UI_PY@@" in _c["source"]:
        _c["source"] = _c["source"].replace("@@UI_PY@@", UI_PY)
assert "\'\'\'" not in APP_PY and not APP_PY.rstrip().endswith("\\")

md("""
## 13) Publish the web app 🚀
This turns the trained model into a **real web app with a permanent link** (a free Hugging Face Space), usable on any phone or laptop,
no Colab needed. It is the same AEye app as step 12: landing page, photo guide, capture screen and result screen.

**One-time setup (2 minutes):**
1. Create a free account at **https://huggingface.co/join**
2. Go to **https://huggingface.co/settings/tokens**, then **Create new token**, choose type **Write**, and copy it
3. Run the next cell and paste the token when asked (or save it in Colab under 🔑 *Secrets* as `HF_TOKEN`)

The cell also creates `anemiaeye_webapp.zip`: the same app as files, if you prefer to upload it by hand at https://huggingface.co/new-space (SDK: Gradio).
""")

code("""# 13) Package and publish the web app
import sys, json, importlib.metadata
SPACE = "anemiaeye_webapp"
os.makedirs(f"{SPACE}/examples", exist_ok=True)

APP_PY = r\'\'\'""" + APP_PY + """\'\'\'
open(f"{SPACE}/app.py", "w", encoding="utf-8").write(APP_PY)
for f in ["anemiaeye_cnn.keras", "anemiaeye_embedder.keras", "linear_models.json", "config.json", "face_landmarker.task"]:
    if os.path.exists(f):
        shutil.copy(f, SPACE)
for f in glob.glob("examples/*.png"):
    shutil.copy(f, f"{SPACE}/examples/")

# TensorFlow/Keras pinned to the versions used for training, so the saved networks load correctly
open(f"{SPACE}/requirements.txt", "w").write("\\n".join([
    f"tensorflow=={tf.__version__}", f"keras=={keras.__version__}",
    "numpy", "scipy", "scikit-image", "pillow", "matplotlib", "mediapipe"]) + "\\n")
open(f"{SPACE}/packages.txt", "w").write("libgl1\\nlibegl1\\nlibgles2\\n")      # system libraries for MediaPipe
open(f"{SPACE}/README.md", "w", encoding="utf-8").write(f\'\'\'---
title: AEye
emoji: 👁️
colorFrom: red
colorTo: pink
sdk: gradio
sdk_version: {gr.__version__}
python_version: "{sys.version_info.major}.{sys.version_info.minor}"
app_file: app.py
pinned: false
---
# AEye
Needle-free anemia screening from a photo of the inner eyelid. Screening aid only, not a medical diagnosis.
\'\'\')
shutil.make_archive(SPACE, "zip", SPACE)
print(f"✅ Web app ready in {SPACE}/ (also zipped as {SPACE}.zip):", sorted(os.listdir(SPACE)))

token = None
try:
    from google.colab import userdata
    token = userdata.get("HF_TOKEN")
except Exception:
    pass
if not token:
    from getpass import getpass
    token = getpass("Paste your Hugging Face WRITE token (or just press Enter to skip publishing): ").strip()
if token:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{HF_SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=SPACE, repo_id=repo_id, repo_type="space")
    print(f"🚀 Published! Your web app: https://huggingface.co/spaces/{repo_id}")
    print("   First start takes about 5–10 minutes (it installs TensorFlow). After that the link stays live.")
else:
    print(f"Publishing skipped. Download {SPACE}.zip (Files panel on the left) and upload its files at "
          "https://huggingface.co/new-space (choose SDK: Gradio).")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    lines = c["source"].split("\n")
    c["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
with open("AEye.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Wrote AEye.ipynb with", len(cells), "cells")
