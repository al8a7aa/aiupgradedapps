# ===================== AEye RELIABILITY UPGRADE =====================
# Paste into a NEW cell in the SAME Colab session (model already trained, data already loaded) and run it.
# Then run AEye_UI_update_cell.py again. No dataset reload needed. Takes about 1-3 minutes.

# Fixed image preparation: white backgrounds saved as opaque RGBA are now removed too
def prepare(img):
    """Standardize one photo: background -> pure black, crop to the tissue, pad to a square (no stretching), resize.
    Works for segmented crops on a flat/transparent background AND for normal photos (then nothing is masked)."""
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

# 11b) Reliability upgrade: recover unreadable photos, 5x5 repeated cross-validation, ensemble, mirror averaging
import os, glob, json, numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, mean_absolute_error

def open_any(path):
    """Open an image; if the file is broken, try OpenCV, then the patient's original eye photo through AEye's auto-crop."""
    try:
        im = Image.open(path); im.load(); return im, "file"
    except Exception:
        pass
    try:
        import cv2
        a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is not None:
            if a.ndim == 2:
                a = np.dstack([a] * 3)
            else:
                a = cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            return Image.fromarray(a), "opencv"
    except Exception:
        pass
    if "auto_crop" in globals():
        for q in sorted(glob.glob(os.path.join(os.path.dirname(path), "*"))):
            n = os.path.basename(q).lower()
            if n.endswith((".jpg", ".jpeg", ".png")) and "palpebral" not in n and "forniceal" not in n:
                try:
                    im = Image.open(q); im.load(); im.thumbnail((1600, 1600))
                    seg, _ = auto_crop(np.asarray(im.convert("RGB")))
                    if (seg.max(-1) > 0).mean() > 0.01:
                        return Image.fromarray(seg.astype("uint8")), "original photo + auto-crop"
                except Exception:
                    pass
    return None, "unreadable"

base = globals().get("df_all", df).copy()
base = base[base.get("is_original", pd.Series(True, index=base.index)).astype(bool)].reset_index(drop=True)
imgs, src = [], []
for p in base.path:
    im, s = open_any(p)
    imgs.append(prepare(im).astype("uint8") if im is not None else None); src.append(s)
base["source"] = src
keep = [i for i, x in enumerate(imgs) if x is not None]
R = base.iloc[keep].reset_index(drop=True)
XR = np.stack([imgs[i] for i in keep])
yR, gR = R.label.values.astype(int), R.group.values
print("Image sources:", base.source.value_counts().to_dict())
print(f"Photos used: {len(R)}  |  anemic {int(yR.sum())}, not anemic {int((1 - yR).sum())}  |  baseline {max(yR.mean(), 1 - yR.mean()) * 100:.1f}%")

# features for each photo and its mirror image (test-time augmentation)
FC, FCm = color_features(XR), color_features(XR[:, :, ::-1])
EM, EMm = embed(XR), embed(XR[:, :, ::-1])
mk_colour = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
mk_deep = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.05, class_weight="balanced"))
both = lambda A, Am, idx: np.vstack([A[idx], Am[idx]])          # train on photos and their mirrors

REPEATS, FOLDS = 5, 5
oof = {k: np.zeros((REPEATS, len(yR))) for k in ("colour", "deep", "ensemble")}
for r in range(REPEATS):
    for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=r).split(FC, yR, gR):
        ytr = np.concatenate([yR[tr], yR[tr]])
        mc, md = mk_colour().fit(both(FC, FCm, tr), ytr), mk_deep().fit(both(EM, EMm, tr), ytr)
        pc = (mc.predict_proba(FC[te])[:, 1] + mc.predict_proba(FCm[te])[:, 1]) / 2
        pdp = (md.predict_proba(EM[te])[:, 1] + md.predict_proba(EMm[te])[:, 1]) / 2
        oof["colour"][r, te], oof["deep"][r, te], oof["ensemble"][r, te] = pc, pdp, (pc + pdp) / 2

def stats(p, y):
    yp = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    sure = (p < 0.4) | (p >= 0.6)                                 # outside the inconclusive zone
    return dict(acc=accuracy_score(y, yp), sens=sens, spec=spec, bal=(sens + spec) / 2, auc=roc_auc_score(y, p),
                sure_share=sure.mean(), sure_acc=accuracy_score(y[sure], yp[sure]) if sure.any() else np.nan)

rows = []
for k in oof:
    s = pd.DataFrame([stats(oof[k][r], yR) for r in range(REPEATS)])
    rows.append({"model": k, **s.mean().to_dict(), "acc_sd": s.acc.std(), "sens_sd": s.sens.std(), "auc_sd": s.auc.std()})
table = pd.DataFrame(rows).set_index("model")
FINAL_KIND = table.bal.idxmax()                                   # most balanced between catching anemia and clearing healthy
show = (table[["acc", "acc_sd", "sens", "spec", "bal", "auc", "sure_share", "sure_acc"]] * 100).round(1)
show.columns = ["Accuracy", "± sd", "Sensitivity", "Specificity", "Balanced acc.", "ROC-AUC x100", "Clear results %", "Accuracy when clear"]
display(show)

# final models trained on ALL photos (the cross-validation above is the honest estimate of how they perform)
yy = np.concatenate([yR, yR])
model_color, model_deep = mk_colour().fit(np.vstack([FC, FCm]), yy), mk_deep().fit(np.vstack([EM, EMm]), yy)
hb_model, hb_mae = None, None
mhb = R.hb.notna().values if "hb" in R else np.zeros(len(R), bool)
if mhb.sum() > 30:
    H, hv = np.hstack([EM, FC]), R.hb.values
    pred = np.zeros(len(R))
    for tr, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(H, yR, gR):
        trm = tr[mhb[tr]]
        pred[te] = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(H[trm], hv[trm]).predict(H[te])
    hb_mae = float(mean_absolute_error(hv[mhb], pred[mhb]))
    hb_model = make_pipeline(StandardScaler(), Ridge(alpha=300.0)).fit(H[mhb], hv[mhb])

NAMES = {"colour": "① Color + LogReg", "deep": "② CNN features + LogReg",
         "ensemble": "Ensemble of colour features and MobileNetV2 features"}
BEST = NAMES[FINAL_KIND]

def predict_prob(img_uint8):
    """Risk of anemia for one prepared image: average of the photo and its mirror image."""
    X = np.stack([img_uint8, img_uint8[:, ::-1]]).astype("uint8")
    ps = []
    if FINAL_KIND in ("colour", "ensemble"):
        ps.append(model_color.predict_proba(color_features(X))[:, 1])
    if FINAL_KIND in ("deep", "ensemble"):
        ps.append(model_deep.predict_proba(embed(X))[:, 1])
    if FINAL_KIND == "cnn":
        ps.append(cnn_prob(X))
    return float(np.mean(ps))

t = table.loc[FINAL_KIND]
CFG = json.load(open("config.json", encoding="utf-8")) if os.path.exists("config.json") else {}
CFG.update(img_size=int(IMG_SIZE), best_model=BEST, final_kind=FINAL_KIND, hb_threshold=globals().get("HB_THRESHOLD"),
           n_photos=int(len(R)), dataset=CFG.get("dataset", globals().get("DATASET_LABEL", "")),
           metrics={"Accuracy": float(t.acc), "Sensitivity (anemic caught)": float(t.sens), "Specificity": float(t.spec),
                    "ROC-AUC": float(t.auc)},
           cv={BEST: {"mean": float(t.acc), "std": float(t.acc_sd)}},
           reliability={"repeats": REPEATS, "folds": FOLDS, "clear_share": float(t.sure_share), "clear_accuracy": float(t.sure_acc),
                        "hb_mae": hb_mae})
json.dump(CFG, open("config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if "linear_to_json" in globals():
    json.dump({"color": linear_to_json(model_color), "deep": linear_to_json(model_deep),
               "hb": linear_to_json(hb_model) if hb_model is not None else None}, open("linear_models.json", "w"))
print(f"\n🏆 Most reliable model: {BEST}")
print(f"✅ {REPEATS}x{FOLDS} cross-validated accuracy {t.acc*100:.1f}% ± {t.acc_sd*100:.1f}  |  sensitivity {t.sens*100:.1f}%  |  "
      f"specificity {t.spec*100:.1f}%  |  ROC-AUC {t.auc:.3f}")
print(f"✅ Clear results on {t.sure_share*100:.0f}% of photos, and {t.sure_acc*100:.1f}% of those are correct "
      f"(the rest are shown as 'inconclusive')" + (f"  |  hemoglobin error ±{hb_mae:.2f} g/dL" if hb_mae else ""))
