# ===================== AEye UI UPDATE =====================
# Paste this into a NEW cell in the SAME Colab session where the model is already trained, and run it.
# It replaces the app's look (AEye, dark theme) and the live-photo auto-crop, and makes the app use the model with the
# best cross-validation score instead of the one picked on the small validation set. No retraining, no dataset reload.
import os, json, numpy as np, pandas as pd, gradio as gr
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab, rgb2hsv
from skimage.filters import threshold_otsu
try:
    gr.close_all()                      # stop the old app
except Exception:
    pass
landmarker = globals().get("landmarker")
if landmarker is not None:
    import mediapipe as mp

# ---- choose BEST by cross-validation (not by the small validation set) ----
_KIND = {"①": "colour", "②": "deep", "③": "cnn"}
if "FINAL_KIND" in globals():
    # Step 11b (reliability upgrade) already ran: it chose the model by 5x5 repeated cross-validation
    # and defined a mirror-averaged predict_prob(). Keep its choice.
    print(f"Model chosen by 5x5 repeated cross-validation (step 11b): {BEST}")
else:
    _cv = globals().get("cv_scores") or {}
    if _cv:
        BEST = max(_cv, key=lambda k: _cv[k]["mean"])
        print(f"Model chosen by 5-fold cross-validation: {BEST} ({_cv[BEST]['mean'] * 100:.1f}% ± {_cv[BEST]['std'] * 100:.1f})")
    else:
        print(f"No cross-validation scores in this session; keeping {BEST}")
    FINAL_KIND = _KIND.get(str(BEST)[:1], "colour")

    def predict_prob(img_uint8):
        """Risk of anemia for one prepared 224x224 image, with the cross-validated model."""
        X = img_uint8[None]
        if FINAL_KIND == "colour": return float(model_color.predict_proba(color_features(X))[0, 1])
        if FINAL_KIND == "deep": return float(model_deep.predict_proba(embed(X))[0, 1])
        return float(cnn_prob(X)[0])

CFG = json.load(open("config.json", encoding="utf-8")) if os.path.exists("config.json") else {}
if CFG.get("best_model") != BEST and "results" in globals() and BEST in results.index:
    # config.json still names the old (validation-picked) model: update it so the app and step 13 use the CV choice
    CFG.update(best_model=BEST, final_kind=FINAL_KIND,
               metrics={k: float(v) for k, v in results.loc[BEST].items() if pd.notna(v)},
               cv=globals().get("cv_scores", CFG.get("cv", {})))
    json.dump(CFG, open("config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
CFG.setdefault("best_model", BEST)
CFG.setdefault("hb_threshold", globals().get("HB_THRESHOLD"))
CFG.setdefault("n_photos", int(df.is_original.sum()) if "is_original" in df else len(df))
CFG.setdefault("cv", globals().get("cv_scores", {}))
if "metrics" not in CFG and "results" in globals() and BEST in results.index:
    CFG["metrics"] = {k: float(v) for k, v in results.loc[BEST].items() if pd.notna(v)}
HB_THRESHOLD = CFG.get("hb_threshold")

# ---- sample photos for the app (unreadable or broken images are skipped) ----
HERE = os.getcwd()
os.makedirs("examples", exist_ok=True)
def _opens(path):
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False
if not any(f.lower().endswith((".png", ".jpg", ".jpeg")) and _opens(os.path.join("examples", f)) for f in os.listdir("examples")):
    for i in range(min(6, len(X_te))):
        try:
            Image.fromarray(np.asarray(X_te[i]).astype("uint8")).save(f"examples/{'anemic' if y_te[i] else 'normal'}_{i}.png")
        except Exception as e:
            print(f"Skipping sample image {i}: {e}")

# ---- latest live-photo auto-crop (iris search, skin removal, eyelid crescent) ----
LOWER_LID = {"right eye": [33, 7, 163, 144, 145, 153, 154, 155, 133],      # face-mesh landmark ids
             "left eye": [362, 382, 381, 380, 374, 373, 390, 249, 263]}

def is_segmented(image):
    """True for dataset-style crops: transparent or flat (uniform) background."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] == 4 and (a[..., 3] < 250).mean() > 0.05:
        return True
    x = a[..., :3].astype("float32"); k = max(2, min(x.shape[:2]) // 20)
    corners = np.concatenate([c.reshape(-1, 3) for c in (x[:k, :k], x[:k, -k:], x[-k:, :k], x[-k:, -k:])])
    bg = np.median(corners, 0)
    return corners.std(0).max() < 12 and (bg.max() < 60 or bg.min() > 230)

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
    """Find the iris (darkest large round blob) in a photo where MediaPipe sees no face (partial face / close-up).
    Returns (cx, cy, r) in pixels, or None."""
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
    """Keep only the outer crescent of the eyelid band (the inner surface of the lid, like the dataset crops),
    dropping the part that folds back toward the eyeball. Works for tilted photos: the band's main direction is
    found with PCA, and the outer (lid-rim) side is the side the curve bulges toward."""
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
    """Returns (image ready for prepare(), explanation)."""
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

# ---- AEye UI ----

# ---------------- AEye web app UI (same code in Colab step 12, the UI-update cell, and the published app) ----------------
import os, json, inspect, html as _html
import numpy as np
import gradio as gr
from PIL import Image

APP_NAME = "AEye"


def _mark(cls="ae-mark"):
    """The AEye logo mark: drop with pulse line + viewfinder brackets (redrawn as SVG, no image file needed)."""
    return (f'<svg class="{cls}" viewBox="0 0 120 100" aria-hidden="true">'
            '<path class="ae-drop" d="M50 6C44 20 22 38 22 60a28 28 0 0 0 56 0C78 38 56 20 50 6Z"/>'
            '<path class="ae-pulse" d="M28 60H40C44 60 45 57 47 52C49 46 50 42 52.5 42C55 42 56 46 58 52C60 57 61 60 65 60H77"/>'
            '<path class="ae-br ae-br1" d="M98 24h8a4 4 0 0 1 4 4v8"/>'
            '<path class="ae-br ae-br2" d="M110 66v8a4 4 0 0 1-4 4h-8"/></svg>')


def _logo(small=True):
    return f'<div class="ae-logo{" ae-logo-sm" if small else ""}">{_mark()}<span>AEye</span></div>'


SPLASH = (f'<div class="ae-splash" aria-hidden="true"><div class="ae-splash-in">{_mark("ae-mark ae-splash-mark")}'
          '<div class="ae-splash-word">AEye</div><div class="ae-splash-tag">Anemia screening from a single photo</div></div></div>')

# ---------- walkthrough illustrations (line art, no emojis) ----------
_ILL = [
    # 1. light: sun + no-flash
    '<svg viewBox="0 0 240 160" class="ae-ill"><circle cx="92" cy="80" r="24" class="i-fill"/>'
    + "".join(f'<line x1="{92 + 34 * np.cos(a):.1f}" y1="{80 + 34 * np.sin(a):.1f}" x2="{92 + 46 * np.cos(a):.1f}" '
              f'y2="{80 + 46 * np.sin(a):.1f}" class="i-line"/>' for a in np.linspace(0, 2 * np.pi, 9)[:-1])
    + '<rect x="160" y="56" width="48" height="48" rx="12" class="i-box"/><path d="M188 64l-12 18h10l-6 16 14-20h-10l6-14z" class="i-line i-join"/>'
      '<line x1="164" y1="100" x2="204" y2="60" class="i-line i-warn"/></svg>',
    # 2. pull the lower eyelid down
    '<svg viewBox="0 0 240 160" class="ae-ill"><path d="M50 70Q120 20 190 70Q120 106 50 70Z" class="i-line i-join"/>'
    '<circle cx="120" cy="64" r="18" class="i-fill"/><circle cx="120" cy="64" r="7" class="i-dark"/>'
    '<path d="M58 76Q120 116 182 76Q120 98 58 76Z" class="i-pink"/>'
    '<path d="M58 76Q120 124 182 76" class="i-line"/>'
    '<rect x="100" y="112" width="40" height="34" rx="16" class="i-box"/>'
    '<path d="M196 92v34m-8-8l8 8 8-8" class="i-line i-join i-accent"/></svg>',
    # 3. hold the phone 10-15 cm away
    '<svg viewBox="0 0 240 160" class="ae-ill"><rect x="30" y="34" width="54" height="96" rx="10" class="i-box"/>'
    '<circle cx="57" cy="46" r="2.5" class="i-dot"/><path d="M42 84Q57 72 72 84Q57 94 42 84Z" class="i-line i-join"/>'
    '<circle cx="57" cy="82" r="5" class="i-fill"/>'
    '<path d="M150 82Q180 62 210 82Q180 98 150 82Z" class="i-line i-join"/><circle cx="180" cy="80" r="8" class="i-fill"/>'
    '<path d="M96 120H138M96 120l8-6M96 120l8 6M138 120l-8-6M138 120l-8 6" class="i-line i-join i-accent"/>'
    '<text x="117" y="108" text-anchor="middle" class="i-text">10-15 cm</text></svg>',
    # 4. look up, check the crop
    '<svg viewBox="0 0 240 160" class="ae-ill"><path d="M120 18v26m-9-9l9-9 9 9" class="i-line i-join i-accent"/>'
    '<path d="M50 84Q120 40 190 84Q120 118 50 84Z" class="i-line i-join"/>'
    '<circle cx="120" cy="70" r="17" class="i-fill"/><circle cx="120" cy="66" r="6" class="i-dark"/>'
    '<path d="M60 90Q120 128 180 90Q120 110 60 90Z" class="i-pink"/>'
    '<circle cx="196" cy="128" r="16" class="i-ok"/><path d="M188 128l6 6 11-12" class="i-line i-join i-okline"/></svg>',
]
GUIDE = [
    ("Find good light", "Face a window or stand under bright white light. Turn the flash off: it leaves white glare on the wet eyelid that looks like pale tissue."),
    ("Pull the lower eyelid down", "Wash your hands, then gently pull the lower eyelid down with one finger until the pink inner surface is clearly visible."),
    ("Hold the phone close", "Keep the phone 10 to 15 cm from the eye, steady and in focus. Fill the frame with the eye rather than the whole face."),
    ("Look up and take the photo", "Look up so the inner eyelid is fully exposed, then take the photo. After the analysis, check that the preview shows only pink eyelid tissue."),
]


def guide_html(i):
    title, body = GUIDE[i]
    dots = "".join(f'<span class="{"on" if k <= i else ""}"></span>' for k in range(len(GUIDE)))
    return (f'<div class="ae-guide" key="{i}"><div class="ae-guide-art">{_ILL[i]}</div><div class="ae-guide-txt">'
            f'<div class="ae-progress">{dots}</div><div class="ae-eyebrow">Step {i + 1} of {len(GUIDE)}</div>'
            f'<h2>{title}</h2><p>{body}</p></div></div>')


MODEL_NAMES = {"Ens": "an ensemble of colour features and MobileNetV2 features", "①": "colour features with logistic regression", "②": "MobileNetV2 deep features with logistic regression",
               "③": "fine-tuned MobileNetV2 convolutional network"}
def model_name():
    return next((v for k, v in MODEL_NAMES.items() if str(BEST).startswith(k)), str(BEST))


def _metrics_html():
    M = CFG.get("metrics", {}); cv = (CFG.get("cv") or {}).get(BEST)
    pct = lambda k: f"{M[k] * 100:.0f}%" if k in M else "-"
    tiles = [("Accuracy", pct("Accuracy"), (f'{rel_n}x cross-validated, &plusmn;{cv["std"] * 100:.0f}' if (rel_n := (CFG.get("reliability") or {}).get("repeats")) and cv else "on photos the model never saw")),
             ("Sensitivity", pct("Sensitivity (anemic caught)"), "anemic cases detected"),
             ("Specificity", pct("Specificity"), "healthy cases cleared"),
             ("ROC-AUC", f'{M["ROC-AUC"]:.2f}' if "ROC-AUC" in M else "-", "0.5 is chance, 1.0 is perfect")]
    rel = CFG.get("reliability") or {}
    if rel.get("clear_accuracy"):
        tiles.append(("When clear", f'{rel["clear_accuracy"] * 100:.0f}%', f'accuracy on the {rel["clear_share"] * 100:.0f}% of photos with a clear result'))
    elif cv:
        tiles.append(("5-fold CV", f'{cv["mean"] * 100:.0f}%', f'accuracy, &plusmn;{cv["std"] * 100:.0f} points'))
    t = "".join(f'<div class="ae-tile"><span class="k">{a}</span><span class="v">{b}</span><span class="h">{c}</span></div>'
                for a, b, c in tiles)
    n = CFG.get("n_photos", "?")
    return (f'<div class="ae-section"><div class="ae-eyebrow">Model</div><h3>Validated on held-out photos</h3>'
            f'<p class="ae-muted">Trained on {n} conjunctiva photos with lab hemoglobin as ground truth. '
            f'Best model on validation: {_html.escape(model_name())}.</p><div class="ae-tiles">{t}</div></div>')


HOME_TOP = (f'<div class="ae-nav">{_logo()}<span class="ae-badge">Research prototype</span></div>'
            '<div class="ae-hero"><div class="ae-hero-txt"><div class="ae-eyebrow">Anemia screening</div>'
            '<h1>A photo of the eye.<br>A screening in seconds.</h1>'
            '<p>AEye reads the inner lower eyelid, where paleness is a clinical sign of anemia, and estimates the risk '
            'without a needle or a lab. Built for clinics and field workers where blood tests are not at hand.</p></div>'
            f'<div class="ae-hero-art"><div class="ae-hero-glow"></div>{_mark("ae-mark ae-hero-mark")}</div></div>')


def home_bottom_html():
    steps = [("01", "Capture", "Take a close photo of the pulled-down lower eyelid with any phone camera."),
             ("02", "Isolate", "Face landmarks and colour segmentation cut out the eyelid tissue, like a clinician's crop."),
             ("03", "Assess", "A trained model measures how pale the tissue is and returns the anemia risk with an explanation.")]
    s = "".join(f'<div class="ae-step"><span class="n">{a}</span><h4>{b}</h4><p>{c}</p></div>' for a, b, c in steps)
    return (f'<div class="ae-section"><div class="ae-eyebrow">How it works</div><div class="ae-steps">{s}</div></div>'
            + _metrics_html() +
            '<p class="ae-foot">AEye is a screening aid, not a medical diagnosis. Confirm any result with a blood test.</p>')


CAPTURE_TOP = ('<div class="ae-screen-head"><div class="ae-eyebrow">Step 2 of 2</div><h2>Take or upload a photo</h2>'
               '<p class="ae-muted">Lower eyelid pulled down, eyes looking up, daylight, no flash.</p></div>')

NOTE_CLEAN = [("image is already a cropped eyelid", "Image was already a cropped eyelid."),
              ("face found → cropped below the lower eyelid", "Face found, region below the lower eyelid selected"),
              ("no full face → found the iris, searching just below it", "Iris found, region below it selected"),
              ("no face or iris found → using the whole photo", "No face or iris found, whole photo used"),
              ("could not isolate the pink tissue → using the crop as it is", "Tissue could not be isolated, crop used as is"),
              ("; pink tissue isolated", ". Eyelid tissue isolated"), ("pink tissue isolated", "Eyelid tissue isolated"),
              ("; ", ". ")]


def result_html(r):
    if r is None:
        return ""
    unsure = 0.4 <= r["p"] < 0.6
    anemic = r["p"] >= 0.5
    cls = "mid" if unsure else ("bad" if anemic else "good")
    pct = round(r["p"] * 100)
    C = 2 * np.pi * 52
    if unsure:
        head = ("Inconclusive", "The result sits too close to the line to call. Retake the photo, or get a blood test.")
    elif anemic:
        head = ("Signs of anemia detected", "The inner eyelid looks paler than this model expects for normal hemoglobin.")
    else:
        head = ("No signs of anemia", "The inner eyelid colour is within the normal range for this model.")
    out = [f'<div class="ae-result {cls}"><div class="ae-res-top">'
           f'<svg class="ae-ring" viewBox="0 0 120 120"><circle cx="60" cy="60" r="52" class="trk"/>'
           f'<circle cx="60" cy="60" r="52" class="val" style="stroke-dasharray:{C:.1f};stroke-dashoffset:{C * (1 - r["p"]):.1f}"/>'
           f'<text x="60" y="58" class="pct">{pct}%</text><text x="60" y="76" class="lbl">anemia risk</text></svg>'
           f'<div class="ae-res-head"><span class="ae-chip">{"Retake or test" if unsure else ("Refer for blood test" if anemic else "Low risk")}</span>'
           f'<h2>{head[0]}</h2><p>{head[1]}</p></div></div>']
    if r.get("hb") is not None:
        lo, hi = 6.0, 18.0
        pos = lambda v: max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))
        thr = [HB_THRESHOLD] if HB_THRESHOLD else [12.0, 13.0]
        marks = "".join(f'<i class="thr" style="left:{pos(v):.1f}%"></i>' for v in thr)
        thr_txt = f"{HB_THRESHOLD:g} g/dL" if HB_THRESHOLD else "12 g/dL for women, 13 g/dL for men"
        out.append(f'<div class="ae-hb"><div class="row"><span>Estimated hemoglobin</span><b>{r["hb"]:.1f} g/dL</b></div>'
                   f'<div class="ae-scale">{marks}<i class="dot" style="left:{pos(r["hb"]):.1f}%"></i></div>'
                   f'<div class="row small"><span>{lo:g}</span><span>WHO anemia threshold: below {thr_txt}</span><span>{hi:g}</span></div></div>')
    nxt = ("Retake the photo in daylight with the eyelid pulled further down. If it stays inconclusive, get a blood test." if unsure else
           "Get a blood hemoglobin test and an iron and nutrition check." if anemic else
           "No urgent action. Screen again if tiredness, paleness or dizziness appear.")
    rel = CFG.get("reliability") or {}
    if rel.get("clear_accuracy") and not unsure:
        out.append(f'<p class="ae-note">When AEye gives a clear result, it was right {rel["clear_accuracy"] * 100:.0f}% of the time '
                   f'in {rel.get("repeats", 5)}x{rel.get("folds", 5)} cross-validation.</p>')
    out.append(f'<div class="ae-next"><span class="k">Next step</span><p>{nxt}</p></div>')
    if r.get("note"):
        note = r["note"]
        for a, b in NOTE_CLEAN:
            note = note.replace(a, b)
        out.append(f'<p class="ae-note">Auto-crop: {_html.escape(note)}</p>')
    out.append('<p class="ae-note">Screening aid only, not a medical diagnosis.</p></div>')
    return "".join(out)


SCREENS = ["home", "guide", "capture", "result"]
def _show(name):
    return [gr.update(visible=(s == name)) for s in SCREENS]


def analyze(image, use_auto_crop):
    if image is None:
        gr.Warning("Add a photo first: take one with the camera or upload it.")
        return (gr.update(), gr.update(), None, *[gr.update() for _ in SCREENS])
    try:
        note = ""
        if use_auto_crop:
            image, note = auto_crop(image)
        img = prepare(image).astype("uint8")
        tissue = img.max(-1) > 0
        if tissue.mean() < 0.02 or img[tissue].mean() < 35:
            gr.Warning("We could not find enough eyelid tissue in this photo. Retake it closer, in daylight, with the lower eyelid pulled down.")
            return (gr.update(), gr.update(), None, *[gr.update() for _ in SCREENS])
        p = float(predict_prob(img))
        hb = None
        _hb = globals().get("hb_model")
        if _hb is not None:
            hb = float(np.clip(_hb.predict(np.hstack([embed(img[None]), color_features(img[None])]))[0], 4.0, 20.0))
        heat = (overlay(img, gradcam(img)) * 255).astype("uint8")
        heat[img.max(-1) == 0] = 0
    except Exception as e:
        gr.Warning(f"Could not analyze this photo ({e}). Try another photo.")
        return (gr.update(), gr.update(), None, *[gr.update() for _ in SCREENS])
    r = dict(p=p, hb=hb, note=note)
    return (result_html(r), heat, r, *_show("result"))


def guide_next(i):
    if i < len(GUIDE) - 1:
        i += 1
        return (i, guide_html(i), gr.update(value="Take the photo" if i == len(GUIDE) - 1 else "Next"),
                *[gr.update() for _ in SCREENS])
    return (i, gr.update(), gr.update(), *_show("capture"))


def guide_back(i):
    if i > 0:
        i -= 1
        return (i, guide_html(i), gr.update(value="Next"), *[gr.update() for _ in SCREENS])
    return (i, gr.update(), gr.update(), *_show("home"))


def open_guide():
    return (0, guide_html(0), gr.update(value="Next"), *_show("guide"))


CSS = r"""
:root, .dark { --ae-bg:#060B18; --ae-s1:#0C1427; --ae-s2:#111B33; --ae-line:rgba(148,168,212,.14); --ae-line2:rgba(148,168,212,.24);
  --ae-text:#E8EDF7; --ae-muted:#8D9AB6; --ae-navy:#0B1F4D; --ae-brand:#A9BFFF; --ae-accent:#7C9CFF;
  --ae-bad:#F26B76; --ae-bad-s:rgba(242,107,118,.12); --ae-good:#3FCB95; --ae-good-s:rgba(63,203,149,.12); --ae-pink:#F09AA0; }
body, gradio-app, .gradio-container, .main, .wrap { background: var(--ae-bg) !important; }
.gradio-container { width: 100% !important; max-width: 1040px !important; margin: 0 auto !important; padding: 12px 20px 32px !important;
  font-feature-settings: "tnum" 1, "ss01" 1; color: var(--ae-text); }
footer { display: none !important; }
.ae-screen { width: 100% !important; animation: aeIn .45s cubic-bezier(.2,.8,.2,1) both; }
@keyframes aeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* logo */
.ae-mark .ae-drop { fill: var(--ae-brand); } .ae-mark .ae-pulse { fill: none; stroke: var(--ae-bg); stroke-width: 4.5; stroke-linecap: round; stroke-linejoin: round; }
.ae-mark .ae-br { fill: none; stroke: var(--ae-brand); stroke-width: 5; stroke-linecap: round; stroke-linejoin: round; }
.ae-logo { display: inline-flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: -.02em; color: var(--ae-text); }
.ae-logo-sm .ae-mark { width: 34px; height: 28px; } .ae-logo-sm span { font-size: 1.3rem; }

/* splash */
.ae-splash { position: fixed; inset: 0; z-index: 10000; background: var(--ae-navy); display: grid; place-items: center;
  animation: aeOut .6s ease 2.4s forwards; }
@keyframes aeOut { to { opacity: 0; visibility: hidden; } }
.ae-splash-in { display: flex; flex-direction: column; align-items: center; }
.ae-splash-mark { width: 148px; height: 124px; overflow: visible; }
.ae-splash .ae-drop { fill: #fff; transform-box: fill-box; transform-origin: 50% 0%; animation: aeDrop .9s cubic-bezier(.2,.9,.25,1.2) both; }
@keyframes aeDrop { from { opacity: 0; transform: translateY(-30px) scale(.8); } to { opacity: 1; transform: none; } }
.ae-splash .ae-pulse { stroke: var(--ae-navy); stroke-dasharray: 90; stroke-dashoffset: 90; animation: aeDraw .8s ease .75s forwards; }
@keyframes aeDraw { to { stroke-dashoffset: 0; } }
.ae-splash .ae-br { stroke: #fff; opacity: 0; animation: aeBr .5s ease 1.2s forwards; }
.ae-splash .ae-br1 { --dx: -8px; --dy: 8px; } .ae-splash .ae-br2 { --dx: -8px; --dy: -8px; }
@keyframes aeBr { from { opacity: 0; transform: translate(var(--dx), var(--dy)); } to { opacity: 1; transform: none; } }
.ae-splash-word { color: #fff; font-size: 2.6rem; font-weight: 700; letter-spacing: -.03em; margin-top: 10px; opacity: 0; animation: aeUp .6s ease 1.45s forwards; }
.ae-splash-tag { color: rgba(255,255,255,.6); font-size: .95rem; margin-top: 6px; opacity: 0; animation: aeUp .6s ease 1.7s forwards; }
@keyframes aeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .ae-splash, .ae-splash * { animation-duration: .01s !important; animation-delay: .2s !important; } }

/* type */
.ae-eyebrow { font-size: .74rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: var(--ae-brand); margin-bottom: 10px; }
.ae-muted { color: var(--ae-muted); line-height: 1.55; margin: 0; }
.ae-nav { display: flex; justify-content: space-between; align-items: center; padding: 6px 0 18px; border-bottom: 1px solid var(--ae-line); }
.ae-badge { font-size: .75rem; color: var(--ae-muted); border: 1px solid var(--ae-line2); border-radius: 999px; padding: 5px 11px; }

/* hero */
.ae-hero { display: grid; grid-template-columns: 1.3fr .9fr; gap: 28px; align-items: center; padding: 44px 0 20px; }
.ae-hero h1 { font-size: clamp(2.1rem, 5vw, 3.4rem); line-height: 1.05; letter-spacing: -.035em; margin: 0 0 18px; color: var(--ae-text); font-weight: 700; }
.ae-hero p { color: var(--ae-muted); font-size: 1.08rem; line-height: 1.6; max-width: 52ch; margin: 0; }
.ae-hero-art { position: relative; display: grid; place-items: center; min-height: 260px; }
.ae-hero-glow { position: absolute; width: 260px; height: 260px; border-radius: 50%;
  background: radial-gradient(circle, rgba(124,156,255,.28), rgba(124,156,255,0) 68%); filter: blur(6px); }
.ae-hero-mark { position: relative; width: 210px; height: 176px; animation: aeFloat 6s ease-in-out infinite; }
@keyframes aeFloat { 50% { transform: translateY(-8px); } }
@media (max-width: 760px) { .ae-hero { grid-template-columns: 1fr; padding-top: 28px; } .ae-hero-art { min-height: 160px; order: -1; } .ae-hero-mark { width: 140px; height: 118px; } }

/* buttons */
#ae-cta-row, #ae-guide-nav, #ae-res-nav { gap: 10px; justify-content: flex-start; }
#ae-cta-row > *, #ae-guide-nav > *, #ae-res-nav > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
.ae-btn-p { background: #F2F5FB !important; color: var(--ae-navy) !important; border: 1px solid #F2F5FB !important; font-weight: 600 !important;
  border-radius: 12px !important; padding: 12px 22px !important; transition: transform .15s ease, background .15s ease !important; }
.ae-btn-p:hover { background: #fff !important; transform: translateY(-1px); }
.ae-btn-s { background: transparent !important; color: var(--ae-text) !important; border: 1px solid var(--ae-line2) !important;
  font-weight: 500 !important; border-radius: 12px !important; padding: 12px 20px !important; }
.ae-btn-s:hover { border-color: var(--ae-brand) !important; }
#ae-analyze { width: 100% !important; padding: 15px !important; font-size: 1.02rem !important; }

/* sections */
.ae-section { margin-top: 40px; }
.ae-section h3 { font-size: 1.45rem; letter-spacing: -.02em; margin: 0 0 6px; color: var(--ae-text); }
.ae-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.ae-step { background: var(--ae-s1); border: 1px solid var(--ae-line); border-radius: 16px; padding: 20px; }
.ae-step .n { font-size: .8rem; color: var(--ae-brand); font-weight: 600; } .ae-step h4 { margin: 10px 0 6px; font-size: 1.05rem; color: var(--ae-text); }
.ae-step p { margin: 0; color: var(--ae-muted); line-height: 1.5; font-size: .93rem; }
.ae-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 16px; }
.ae-tile { background: var(--ae-s1); border: 1px solid var(--ae-line); border-radius: 16px; padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }
.ae-tile .k { font-size: .8rem; color: var(--ae-muted); } .ae-tile .v { font-size: 1.9rem; font-weight: 700; letter-spacing: -.02em; color: var(--ae-text); }
.ae-tile .h { font-size: .74rem; color: var(--ae-muted); }
.ae-foot { color: var(--ae-muted); font-size: .8rem; text-align: center; margin: 36px 0 4px; }
@media (max-width: 760px) { .ae-steps { grid-template-columns: 1fr; } }

/* guide */
.ae-guide { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; align-items: center; background: var(--ae-s1);
  border: 1px solid var(--ae-line); border-radius: 20px; padding: 28px; animation: aeIn .4s ease both; }
.ae-guide-art { background: var(--ae-s2); border-radius: 16px; display: grid; place-items: center; padding: 18px; }
.ae-ill { width: 100%; max-width: 320px; height: auto; }
.ae-ill .i-line { fill: none; stroke: var(--ae-brand); stroke-width: 3; stroke-linecap: round; }
.ae-ill .i-join { stroke-linejoin: round; } .ae-ill .i-accent { stroke: var(--ae-text); } .ae-ill .i-warn { stroke: var(--ae-bad); }
.ae-ill .i-fill { fill: rgba(169,191,255,.18); stroke: var(--ae-brand); stroke-width: 3; }
.ae-ill .i-dark { fill: var(--ae-brand); } .ae-ill .i-dot { fill: var(--ae-brand); }
.ae-ill .i-box { fill: none; stroke: var(--ae-muted); stroke-width: 3; }
.ae-ill .i-pink { fill: rgba(240,154,160,.55); stroke: var(--ae-pink); stroke-width: 2; }
.ae-ill .i-ok { fill: var(--ae-good-s); stroke: var(--ae-good); stroke-width: 2.5; } .ae-ill .i-okline { stroke: var(--ae-good); }
.ae-ill .i-text { fill: var(--ae-text); font: 600 13px Inter, system-ui, sans-serif; }
.ae-guide h2 { font-size: 1.7rem; letter-spacing: -.02em; margin: 0 0 10px; color: var(--ae-text); }
.ae-guide p { color: var(--ae-muted); line-height: 1.6; margin: 0; font-size: 1.02rem; }
.ae-progress { display: flex; gap: 6px; margin-bottom: 18px; }
.ae-progress span { height: 4px; flex: 1; border-radius: 4px; background: var(--ae-line2); transition: background .3s; }
.ae-progress span.on { background: var(--ae-brand); }
@media (max-width: 760px) { .ae-guide { grid-template-columns: 1fr; padding: 18px; gap: 18px; } }

/* screens */
.ae-screen-head { padding: 22px 0 12px; } .ae-screen-head h2 { font-size: 1.8rem; letter-spacing: -.02em; margin: 0 0 6px; color: var(--ae-text); }
.ae-topbar { display: flex; justify-content: space-between; align-items: center; padding: 6px 0 14px; border-bottom: 1px solid var(--ae-line); }

/* result */
.ae-result { background: var(--ae-s1); border: 1px solid var(--ae-line); border-radius: 20px; padding: 24px; --c: var(--ae-good); --cs: var(--ae-good-s); }
.ae-result.bad { --c: var(--ae-bad); --cs: var(--ae-bad-s); }
.ae-result.mid { --c: #F2B56B; --cs: rgba(242,181,107,.12); }
.ae-res-top { display: flex; gap: 22px; align-items: center; flex-wrap: wrap; }
.ae-ring { width: 128px; height: 128px; flex: none; }
.ae-ring .trk { fill: none; stroke: var(--ae-line2); stroke-width: 9; }
.ae-ring .val { fill: none; stroke: var(--c); stroke-width: 9; stroke-linecap: round; transform: rotate(-90deg); transform-origin: 60px 60px;
  animation: aeRing 1s cubic-bezier(.2,.8,.2,1) both; }
@keyframes aeRing { from { stroke-dashoffset: 327; } }
.ae-ring .pct { fill: var(--ae-text); font: 700 26px Inter, system-ui, sans-serif; text-anchor: middle; }
.ae-ring .lbl { fill: var(--ae-muted); font: 500 10px Inter, system-ui, sans-serif; text-anchor: middle; letter-spacing: .04em; }
.ae-res-head { flex: 1; min-width: 220px; } .ae-res-head h2 { font-size: 1.5rem; letter-spacing: -.02em; margin: 10px 0 6px; color: var(--ae-text); }
.ae-res-head p { margin: 0; color: var(--ae-muted); line-height: 1.5; }
.ae-chip { display: inline-block; font-size: .75rem; font-weight: 600; letter-spacing: .04em; color: var(--c); background: var(--cs);
  border: 1px solid var(--c); border-radius: 999px; padding: 4px 10px; }
.ae-hb { margin-top: 22px; } .ae-hb .row { display: flex; justify-content: space-between; color: var(--ae-text); gap: 8px; }
.ae-hb .row b { font-size: 1.2rem; } .ae-hb .row.small { font-size: .75rem; color: var(--ae-muted); margin-top: 6px; }
.ae-scale { position: relative; height: 8px; border-radius: 8px; margin-top: 12px;
  background: linear-gradient(90deg, #F26B76 0%, #F2B56B 45%, #3FCB95 75%, #3FCB95 100%); }
.ae-scale .thr { position: absolute; top: -5px; width: 2px; height: 18px; background: var(--ae-text); opacity: .5; }
.ae-scale .dot { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; transform: translate(-50%, -50%);
  background: var(--ae-bg); border: 4px solid var(--ae-text); }
.ae-next { margin-top: 20px; padding: 14px 16px; border-radius: 14px; background: var(--cs); border: 1px solid var(--ae-line); }
.ae-next .k { font-size: .75rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--c); }
.ae-next p { margin: 6px 0 0; color: var(--ae-text); line-height: 1.5; }
.ae-note { font-size: .78rem; color: var(--ae-muted); margin: 12px 0 0; }

/* gradio components inside the dark theme */
.block, .form { background: var(--ae-s1) !important; border-color: var(--ae-line) !important; border-radius: 16px !important; }
.ae-plain .html-container, .ae-plain > div { padding-left: 0 !important; padding-right: 0 !important; }
.ae-plain, .ae-plain > .block, .ae-plain .prose { background: transparent !important; border: none !important; padding: 0 !important; box-shadow: none !important; }
"""

_DARK = dict(body_background_fill="#060B18", body_text_color="#E8EDF7", body_text_color_subdued="#8D9AB6",
             background_fill_primary="#0C1427", background_fill_secondary="#111B33", block_background_fill="#0C1427",
             block_border_color="rgba(148,168,212,.14)", block_label_background_fill="#111B33", block_label_text_color="#A9BFFF",
             block_title_text_color="#E8EDF7", border_color_primary="rgba(148,168,212,.18)", color_accent="#7C9CFF",
             color_accent_soft="rgba(124,156,255,.18)", input_background_fill="#111B33", input_border_color="rgba(148,168,212,.2)",
             button_primary_background_fill="#F2F5FB", button_primary_background_fill_hover="#FFFFFF", button_primary_text_color="#0B1F4D",
             button_secondary_background_fill="transparent", button_secondary_text_color="#E8EDF7",
             checkbox_background_color="#111B33", checkbox_background_color_selected="#7C9CFF", checkbox_border_color="rgba(148,168,212,.3)",
             checkbox_label_background_fill="#0C1427", checkbox_label_text_color="#E8EDF7", link_text_color="#A9BFFF",
             panel_background_fill="#0C1427", block_shadow="none", shadow_drop="none")
THEME = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
_ok = set(inspect.signature(THEME.set).parameters)
THEME = THEME.set(**{k: v for k, v in _DARK.items() if k in _ok}, **{k + "_dark": v for k, v in _DARK.items() if k + "_dark" in _ok})
FORCE_DARK = "() => { document.body.classList.add('dark'); document.documentElement.style.colorScheme = 'dark'; }"
_bp = inspect.signature(gr.Blocks.__init__).parameters
_style = dict(theme=THEME, css=CSS, js=FORCE_DARK)
_blocks_kw = {k: v for k, v in _style.items() if k in _bp}
_launch_kw = {k: v for k, v in _style.items() if k not in _bp}
_ex_dir = os.path.join(HERE, "examples")


def _readable(path):
    """True if the file is an image that opens; unreadable sample files are skipped instead of breaking the app."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


EXAMPLES = sorted(os.path.join(_ex_dir, f) for f in os.listdir(_ex_dir)
                  if f.lower().endswith((".png", ".jpg", ".jpeg")) and _readable(os.path.join(_ex_dir, f))) if os.path.isdir(_ex_dir) else []
TO_TOP = "() => window.scrollTo({top: 0, behavior: 'smooth'})"

with gr.Blocks(title="AEye: anemia screening from a photo of the eye", **_blocks_kw) as demo:
    gr.HTML(SPLASH, elem_classes="ae-plain")
    step = gr.State(0)
    last = gr.State(None)

    with gr.Column(visible=True, elem_classes="ae-screen") as scr_home:
        gr.HTML(HOME_TOP, elem_classes="ae-plain")
        with gr.Row(elem_id="ae-cta-row"):
            b_start = gr.Button("Start screening", elem_classes="ae-btn-p")
            b_skip = gr.Button("Skip to camera", elem_classes="ae-btn-s")
        gr.HTML(home_bottom_html(), elem_classes="ae-plain")

    with gr.Column(visible=False, elem_classes="ae-screen") as scr_guide:
        gr.HTML(f'<div class="ae-topbar">{_logo()}<span class="ae-badge">Photo guide</span></div>'
                '<div class="ae-screen-head"><div class="ae-eyebrow">Step 1 of 2</div><h2>How to take a correct photo</h2>'
                '<p class="ae-muted">Four quick steps. The model only works well on photos like this.</p></div>', elem_classes="ae-plain")
        g_view = gr.HTML(guide_html(0), elem_classes="ae-plain")
        with gr.Row(elem_id="ae-guide-nav"):
            g_back = gr.Button("Back", elem_classes="ae-btn-s")
            g_next = gr.Button("Next", elem_classes="ae-btn-p")

    with gr.Column(visible=False, elem_classes="ae-screen") as scr_capture:
        gr.HTML(f'<div class="ae-topbar">{_logo()}<span class="ae-badge">Capture</span></div>' + CAPTURE_TOP, elem_classes="ae-plain")
        inp = gr.Image(type="numpy", image_mode="RGBA", sources=["webcam", "upload"], label="Eye photo", height=360)
        auto = gr.Checkbox(value=True, label="Isolate the eyelid automatically")
        b_an = gr.Button("Analyze photo", elem_id="ae-analyze", elem_classes="ae-btn-p")
        with gr.Row(elem_id="ae-guide-nav"):
            b_guide2 = gr.Button("Open photo guide", elem_classes="ae-btn-s")
            b_home2 = gr.Button("Home", elem_classes="ae-btn-s")
        if EXAMPLES:
            gr.Examples(examples=EXAMPLES, inputs=[inp], label="Or try a sample photo", examples_per_page=8)

    with gr.Column(visible=False, elem_classes="ae-screen") as scr_result:
        gr.HTML(f'<div class="ae-topbar">{_logo()}<span class="ae-badge">Result</span></div>'
                '<div class="ae-screen-head"><div class="ae-eyebrow">Result</div><h2>Screening result</h2></div>', elem_classes="ae-plain")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=300):
                res = gr.HTML(elem_classes="ae-plain")
            with gr.Column(scale=2, min_width=260):
                saw = gr.Image(label="What the model analyzed", interactive=False, height=300)
        with gr.Row(elem_id="ae-res-nav"):
            b_again = gr.Button("Scan another photo", elem_classes="ae-btn-p")
            b_home3 = gr.Button("Home", elem_classes="ae-btn-s")

    screens = [scr_home, scr_guide, scr_capture, scr_result]
    b_start.click(open_guide, None, [step, g_view, g_next, *screens]).then(None, None, None, js=TO_TOP)
    b_guide2.click(open_guide, None, [step, g_view, g_next, *screens]).then(None, None, None, js=TO_TOP)
    b_skip.click(lambda: _show("capture"), None, screens).then(None, None, None, js=TO_TOP)
    g_next.click(guide_next, step, [step, g_view, g_next, *screens]).then(None, None, None, js=TO_TOP)
    g_back.click(guide_back, step, [step, g_view, g_next, *screens]).then(None, None, None, js=TO_TOP)
    for b in (b_home2, b_home3):
        b.click(lambda: _show("home"), None, screens).then(None, None, None, js=TO_TOP)
    b_again.click(lambda: (None, *_show("capture")), None, [inp, *screens]).then(None, None, None, js=TO_TOP)
    b_an.click(lambda: gr.update(value="Analyzing...", interactive=False), None, b_an) \
        .then(analyze, [inp, auto], [res, saw, last, *screens]) \
        .then(lambda: gr.update(value="Analyze photo", interactive=True), None, b_an) \
        .then(None, None, None, js=TO_TOP)

demo.launch(share=True, **_launch_kw)
