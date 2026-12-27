"""
Adaptive enhancement pipeline for photographed book pages.

Input is the page crop produced by page_extraction.py. Every step is
conditional: the page is measured, and a filter runs only when its
degradation is actually present. Running all filters on every image was the
mistake the brief warns about - a median filter on a clean page destroys thin
strokes, an unsharp mask amplifies noise, and CLAHE on even lighting only
amplifies noise in flat areas.

Pipeline order (each stage sees the previous one's output):

    denoise (matched to the noise type: gaussian / salt&pepper / periodic)
      -> illumination correction (grayscale CLAHE)
      -> contrast stretch (percentile clip)
      -> unsharp mask
      -> Sauvola binarisation (output only)

Usage:
    python enhance.py                    # batch: page_crops/*.png -> enhanced/
    python enhance.py --single 1_1       # one page -> enhanced/1_1_*.png
    python enhance.py --demo-synthetic   # verify noise routing with ground truth
"""

import csv
import os
import sys

import cv2
import numpy as np

from dataset_analysis import estimate_noise_sigma, illumination_unevenness

BASE = os.path.dirname(os.path.abspath(__file__))
CROP_DIR = os.path.join(BASE, "page_crops")
OUT_DIR = os.path.join(BASE, "enhanced")
GRID_DIR = os.path.join(BASE, "analysis")
BENCH_DIR = os.path.join(BASE, "synthetic_benchmark")

# --------------------------------------------------------- decision thresholds
# Calibrated on the 129 extracted page crops and the self-built degraded pages
# (`dataset/degraded/`, 129 pages per noise type, see the report):
#   - uneven: median crop 0.50, p25 0.30 -> 0.38 flags the shadowed half
#   - impulse: clean crops max 0.0056, salt&pepper pages (density 3..6%) min
#     0.0157 -> 0.008 separates them; a Gaussian page can also reach 0.013, so
#     the noise type is chosen by the largest indicator/threshold score
#   - periodic: clean crops max 42, periodic pages (amp 20..28) min 55 -> 47
#   - noise sigma: clean crops max 4.5 (JPEG), Gaussian pages min 13.3 -> 7
#   - contrast: low-contrast crops sit under ~110 (p95 - p5, 0..255)
#   - sharpness: blurry crops sit under ~200 (variance of Laplacian)
T_UNEVEN = 0.38        # illumination_unevenness above this -> apply CLAHE
T_NOISE_SIGMA = 7.0    # robust sigma above this -> apply denoise
T_IMPULSE = 0.008      # isolated extreme pixels (salt & pepper indicator)
T_PERIODIC = 47.0      # FFT spike ratio above this -> periodic noise
T_CONTRAST = 110.0     # p95-p5 below this -> contrast stretch
T_SHARP = 200.0        # Laplacian variance below this -> unsharp

CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)
UNSHARP_AMOUNT = 1.5
UNSHARP_SIGMA = 1.2


# ------------------------------------------------------------------ measures
def periodic_strength(gray):
    """Peak of |FFT| / smoothed |FFT| away from the DC region.

    A periodic stripe puts two narrow spikes in the spectrum; a natural page
    does not raise that ratio far above its neighbours. Returns 0 if the
    spectrum has no clear spike.
    """
    small = gray
    if max(gray.shape) > 1024:
        f = 1024.0 / max(gray.shape)
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    fshift = np.fft.fftshift(np.fft.fft2(small.astype(np.float32)))
    mag = np.abs(fshift)
    smooth = cv2.GaussianBlur(mag, (0, 0), sigmaX=max(h, w) / 60.0)
    ratio = mag / (smooth + 1e-6)
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
    ratio[radius < 0.03 * min(h, w)] = 0.0
    return float(ratio.max())


def impulse_ratio(gray):
    """Fraction of pixels that are isolated extremes (salt & pepper).

    The spikes survive the perspective warp as *smeared* dots (the warp is
    bilinear), so the extremes are widened a little: a spike is a pixel that
    differs from its 3x3 median by more than 60 and sits near black or white.
    """
    med = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med.astype(np.int16))
    extreme = (gray <= 45) | (gray >= 210)
    return float(np.mean((diff > 60) & extreme))


def measure(img):
    """All measured degradations of an image (grayscale or BGR)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    p5, p95 = np.percentile(gray, [5, 95])
    return {
        "contrast": float(p95 - p5),
        "brightness": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "noise_sigma": estimate_noise_sigma(gray),
        "impulse": impulse_ratio(gray),
        "periodic": periodic_strength(gray),
        "uneven": illumination_unevenness(gray),
    }


def classify_noise(m):
    """Which denoiser (if any) the measurements call for.

    Each indicator is divided by its decision threshold and the strongest one
    wins, provided it exceeds 1.0. Picking by order instead would misread a
    heavily grainy page (whose extreme-pixel fraction can also rise) as salt &
    pepper, even though its Gaussian evidence is much stronger.
    """
    scores = {
        "salt_pepper": m["impulse"] / T_IMPULSE,
        "periodic": m["periodic"] / T_PERIODIC,
        "gaussian": m["noise_sigma"] / T_NOISE_SIGMA,
    }
    kind = max(scores, key=scores.get)
    return kind if scores[kind] > 1.0 else "none"


# -------------------------------------------------------------------- filters
def fix_illumination(gray):
    """CLAHE on luminance.

    Working on grayscale (not on LAB of the colour photo) avoids amplifying
    the colour cast of pages photographed in shade - a white page in grass
    shadow turned visibly blue when CLAHE ran on the L channel of LAB.
    """
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)
    return clahe.apply(gray)


def band_reject(gray, notch_radius=6, n_peaks=8):
    """Null spectral spikes (periodic stripes) without touching the rest."""
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.abs(f)
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    smooth = cv2.GaussianBlur(mag, (0, 0), sigmaX=max(h, w) / 60.0)
    ratio = mag / (smooth + 1e-6)
    yy, xx = np.ogrid[:h, :w]
    ratio[np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) < 0.03 * min(h, w)] = 0.0
    peaks = np.argsort(ratio.ravel())[-n_peaks:]
    mask = np.ones((h, w), np.float32)
    for k in peaks:
        y, x = np.unravel_index(k, mag.shape)
        mask[np.sqrt((yy - y) ** 2 + (xx - x) ** 2) < notch_radius] = 0.0
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f * mask)))
    return np.clip(out, 0, 255).astype(np.uint8)


def denoise(gray, kind, sigma=15.0):
    """Matched denoiser.

    - gaussian: non-local means, strength proportional to the measured noise
      sigma. On the degraded pages it recovered more text than a plain
      Gaussian blur at equal or better PSNR.
    - salt_pepper: 3x3 median (a 5x5 median blurs thin strokes: 1292 -> 629
      characters on the degraded sample).
    - periodic: band-reject notch in the Fourier domain.
    """
    if kind == "gaussian":
        h = float(np.clip(0.85 * sigma, 8.0, 20.0))
        return cv2.fastNlMeansDenoising(gray, None, h, 7, 21)
    if kind == "salt_pepper":
        return cv2.medianBlur(gray, 3)
    if kind == "periodic":
        return band_reject(gray)
    return gray


def stretch_contrast(gray):
    """Linear stretch between the 1st and 99th percentiles."""
    lo, hi = np.percentile(gray, [1, 99])
    if hi - lo < 1:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo),
                   0, 255).astype(np.uint8)


def unsharp(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), UNSHARP_SIGMA)
    return cv2.addWeighted(gray, UNSHARP_AMOUNT, blur, 1 - UNSHARP_AMOUNT, 0)


def sauvola(gray, window=31, k=0.2, r=128.0):
    """Local threshold that adapts to background brightness and texture."""
    g = gray.astype(np.float32)
    win = (window, window)
    mean = cv2.boxFilter(g, -1, win, normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, win, normalize=True,
                       borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    thresh = mean * (1.0 + k * (std / r - 1.0))
    return ((g > thresh).astype(np.uint8) * 255)


# -------------------------------------------------------------------- pipeline
def enhance_page(bgr, force_steps=None):
    """Run the adaptive pipeline; return (final_gray, binary, steps, before, after).

    force_steps is for the GUI / report: a dict of step->bool that overrides
    the measurement (so a user can see what happens when a filter is applied
    to an image that does not need it).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    img = gray
    before = measure(img)
    steps = []

    def want(name, flag):
        if force_steps is not None and name in force_steps:
            return bool(force_steps[name])
        return flag

    # Denoise before local contrast enhancement: CLAHE on a grainy page lifts
    # the grain into the visible range, and a denoiser calibrated on the
    # original sigma can no longer remove it. Measured on the degraded pages:
    # denoise-then-CLAHE 1569 characters vs CLAHE-then-denoise 975 (Gaussian).
    noise_kind = classify_noise(before)
    if force_steps and "denoise" in force_steps:
        noise_kind = force_steps["denoise"] or "none"
    if noise_kind != "none":
        img = denoise(img, noise_kind, before["noise_sigma"])
        steps.append("denoise:" + noise_kind)

    if want("clahe", before["uneven"] > T_UNEVEN):
        img = fix_illumination(img)
        steps.append("clahe")

    m = measure(img)
    if want("stretch", m["contrast"] < T_CONTRAST):
        img = stretch_contrast(img)
        steps.append("contrast_stretch")

    m = measure(img)
    if want("unsharp", m["sharpness"] < T_SHARP):
        img = unsharp(img)
        steps.append("unsharp")

    binary = sauvola(img)
    after = measure(img)
    return img, binary, steps, before, after


def metric_line(m):
    return (f"contrast={m['contrast']:.0f} sharp={m['sharpness']:.0f} "
            f"noise={m['noise_sigma']:.1f} impulse={m['impulse']:.4f} "
            f"periodic={m['periodic']:.1f} uneven={m['uneven']:.2f}")


def make_grid(items, out_path, cell=380, limit=4):
    rows = []
    for name in items[:limit]:
        stem = os.path.splitext(name)[0]
        page = cv2.imread(os.path.join(CROP_DIR, stem + ".png"))
        enh = cv2.imread(os.path.join(OUT_DIR, stem + "_enhanced.png"))
        bina = cv2.imread(os.path.join(OUT_DIR, stem + "_binary.png"))
        if page is None or enh is None or bina is None:
            continue
        tiles = []
        for img, label in ((page, "page"), (enh, "enhanced"), (bina, "binary")):
            t = cv2.resize(img, (int(cell * img.shape[1] / img.shape[0]), cell),
                           interpolation=cv2.INTER_AREA)
            t = t[:, :cell]
            if t.shape[1] < cell:
                t = cv2.copyMakeBorder(t, 0, 0, 0, cell - t.shape[1],
                                       cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(t, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 160, 255), 2, cv2.LINE_AA)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    if not rows:
        return
    grid = np.vstack(rows)
    os.makedirs(GRID_DIR, exist_ok=True)
    cv2.imwrite(out_path, grid)
    print(f"Wrote {out_path}")


def main():
    args = sys.argv[1:]
    os.makedirs(OUT_DIR, exist_ok=True)

    if "--single" in args:
        name = args[args.index("--single") + 1]
        if not name.lower().endswith(".png"):
            name += ".png"
        path = os.path.join(CROP_DIR, name)
        bgr = cv2.imread(path)
        if bgr is None:
            raise SystemExit(f"Could not read {path}")
        img, binary, steps, before, after = enhance_page(bgr)
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(OUT_DIR, stem + "_enhanced.png"), img)
        cv2.imwrite(os.path.join(OUT_DIR, stem + "_binary.png"), binary)
        print(f"{name}: steps={steps or ['none']}")
        print("  before:", metric_line(before))
        print("  after :", metric_line(after))
        return

    files = sorted(f for f in os.listdir(CROP_DIR)
                   if f.lower().endswith(".png"))
    if not files:
        raise SystemExit("No page crops found - run page_extraction.py first.")

    print(f"Enhancing {len(files)} page crop(s)")
    rows = []
    for i, f in enumerate(files, 1):
        stem = os.path.splitext(f)[0]
        bgr = cv2.imread(os.path.join(CROP_DIR, f))
        if bgr is None:
            continue
        img, binary, steps, before, after = enhance_page(bgr)
        cv2.imwrite(os.path.join(OUT_DIR, stem + "_enhanced.png"), img)
        cv2.imwrite(os.path.join(OUT_DIR, stem + "_binary.png"), binary)
        rows.append({
            "file": f,
            "steps": ";".join(steps) or "none",
            "contrast_before": round(before["contrast"], 1),
            "contrast_after": round(after["contrast"], 1),
            "sharpness_before": round(before["sharpness"], 1),
            "sharpness_after": round(after["sharpness"], 1),
            "noise_before": round(before["noise_sigma"], 2),
            "noise_after": round(after["noise_sigma"], 2),
            "impulse_before": round(before["impulse"], 4),
            "periodic_before": round(before["periodic"], 2),
            "uneven_before": round(before["uneven"], 3),
            "uneven_after": round(after["uneven"], 3),
        })
        if i % 25 == 0:
            print(f"  {i}/{len(files)}")

    report = os.path.join(OUT_DIR, "enhance_report.csv")
    with open(report, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {report}")

    from collections import Counter
    c = Counter()
    for r in rows:
        for s in r["steps"].split(";"):
            c[s] += 1
    print("\nApplied steps")
    for k, v in c.most_common():
        print(f"  {k:<22} {v}/{len(rows)}")

    make_grid([r["file"] for r in rows], os.path.join(GRID_DIR,
                                                       "enhancement_grid.jpg"))


if __name__ == "__main__":
    main()
