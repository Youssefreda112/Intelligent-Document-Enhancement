"""Streamlit app - run with:  streamlit run app.py  (or press Run in VS Code)"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx


HAS_TESS = False


# ===== Image processing =====

def estimate_noise_sigma(gray):
    """Robust noise estimate using MAD of the median-filter residual."""
    med = cv2.medianBlur(gray, 3).astype(np.float32)
    resid = gray.astype(np.float32) - med
    mad = np.median(np.abs(resid))
    return float(1.4826 * mad)


def illumination_unevenness(gray, grid=8):
    """Ratio between brightest and darkest local block (0 = even, 1 = extreme)."""
    h, w = gray.shape
    bh, bw = max(1, h // grid), max(1, w // grid)
    means = []
    for i in range(grid):
        for j in range(grid):
            block = gray[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
            if block.size:
                means.append(float(block.mean()))
    if not means:
        return 0.0
    hi, lo = max(means), min(means)
    return 0.0 if hi <= 0 else (hi - lo) / hi


DETECT_MAX = 1000       # detection runs on a downscaled copy


SCORE_MAX = 900         # candidate scoring size


OUT_MAX = 2200          # cap on the warped crop


MIN_AREA_FRAC = 0.02    # page must cover at least 2% of the frame


MAX_AREA_FRAC = 0.97


MIN_SIDE_RATIO = 0.33   # pages in frame are not thin slivers


MIN_PAGE_SCORE = 0.30


MAX_OCR_CANDIDATES = 6  # shortlist size for the OCR tie-break


MIN_OCR_Q = 6.0         # below this even the best candidate is not a page


# ------------------------------------------------------------------ geometry
def warp_page(bgr, quad, max_side=OUT_MAX):
    """Warp a boundary-ordered quad to a rectangle.

    quad must be ordered around the boundary (contour order). Because the
    mapping follows that order, the result is never mirrored; it may land
    rotated by a multiple of 90 degrees, which choose_orientation() fixes.
    """
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    # Signed area must match the destination rectangle's winding. A contour
    # walks its boundary in the opposite direction, and mapping that onto the
    # rectangle gives a homography with a reflection - the text comes out
    # mirrored. Checking the sign (rather than trusting any one contour
    # source) is what makes the warp reflect only when it should.
    x, y = pts[:, 0], pts[:, 1]
    signed = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed < 0:
        pts = pts[::-1].copy()
    d = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    w = max(d[0], d[2])
    h = max(d[1], d[3])
    if min(w, h) < 12:
        return None
    scale = min(1.0, max_side / max(w, h))
    W, H = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    m = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(bgr, m, (W, H), flags=cv2.INTER_CUBIC)


def full_frame_quad(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)


# --------------------------------------------------------------------- masks
def paper_mask(bgr):
    """Bright relative to the local background, and desaturated.

    Comparing against a heavily blurred copy makes the mask survive shadows:
    the page stays brighter than the desk/grass around it even in shade.
    The morphology is deliberately light (3 px): closing with a big kernel
    merges the page with textured grass or carpet, which made whole frames
    read as "paper".
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    sigma = max(9.0, 0.035 * min(h, w))
    k = int(sigma * 7) | 1
    background = cv2.GaussianBlur(gray, (k, k), sigma)

    rel = gray.astype(np.float32) - background.astype(np.float32)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]

    m = ((rel > 4) & (sat < 95) & (gray > 55)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), 1)
    return m


def quad_from_contour(c):
    """Approximate a contour to 4 corners; fall back to a fitted rectangle."""
    for eps in (0.015, 0.02, 0.03, 0.045, 0.06, 0.08, 0.11):
        approx = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    return cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)


# ------------------------------------------------------------------- scoring
def text_map(bgr, max_side=800):
    """Binary map of *text-like* strokes plus simple statistics.

    Only small, stroke-sized dark components survive: large blobs (shadows,
    object outlines, keyboard bodies) are dropped. On a page crop the
    remaining strokes form rows, which is the cue used for scoring.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h0, w0 = gray.shape
    if max(h0, w0) > max_side:
        f = max_side / float(max(h0, w0))
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = gray.shape

    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binv, 8)
    keep = np.zeros_like(binv)
    for i in range(1, n):
        _x, _y, _w, hh, area = stats[i]
        if area < 6 or area > 0.01 * h * w or hh > 0.15 * h:
            continue
        keep[lab == i] = 255
    return keep


def text_stats(bgr):
    """(density, row contrast, components) of text-like strokes in a crop."""
    keep = text_map(bgr)
    if keep.size == 0:
        return 0.0, 0.0, 0
    dens = float(np.count_nonzero(keep)) / keep.size
    rows = keep.sum(axis=1, dtype=np.float64)
    row_cv = float(rows.std() / (rows.mean() + 1e-6)) if rows.mean() > 0 else 0.0
    return dens, row_cv, int(np.count_nonzero(keep))


def page_score(bgr):
    """How much does this crop look like a printed page? Range 0..1.

    Text lines give a high row-projection variance; a busy background
    (grass, gravel, keyboard) gives dense but unstructured strokes, so the
    structural term is what separates the two.
    """
    if bgr is None or min(bgr.shape[:2]) < 40:
        return 0.0
    dens, row_cv, strokes = text_stats(bgr)
    if strokes < 150:
        return 0.0
    if not (0.004 <= dens <= 0.32):
        return 0.0
    line_score = min(1.0, row_cv / 1.5)
    dens_score = min(1.0, dens / 0.05)
    return 0.65 * line_score + 0.35 * dens_score


# -------------------------------------------------------------- candidates
def smooth(comp, k=9, it=2):
    """Close ink holes inside one component without growing it."""
    return cv2.morphologyEx(comp, cv2.MORPH_CLOSE,
                            np.ones((k, k), np.uint8), iterations=it)


def edge_mask(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    e = cv2.Canny(blur, 40, 120)
    e = cv2.dilate(e, np.ones((3, 3), np.uint8), 1)
    return cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), 2)


def text_blob_mask(small):
    """Where strokes cluster: dilate them until they merge into regions."""
    keep = text_map(small)
    m = cv2.dilate(keep, np.ones((15, 15), np.uint8), 2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8), 2)
    return cv2.erode(m, np.ones((9, 9), np.uint8), 1)


def paper_fraction(mask, quad, scale=1.0):
    """Share of paper pixels inside the quad (mask lives at detection size)."""
    m = np.zeros(mask.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(quad, np.float32) * scale)
                       .astype(np.int32), 255)
    if not np.any(m):
        return 0.0
    return float(np.mean(mask[m > 0] > 0))


def side_lengths(quad):
    p = np.asarray(quad, np.float32).reshape(4, 2)
    return [float(np.linalg.norm(p[(i + 1) % 4] - p[i])) for i in range(4)]


def paper_components(mask, total, keep_n=5):
    """Quads for the largest connected paper regions."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    order = sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA],
                   reverse=True)[:keep_n]
    out = []
    for i in order:
        area = float(stats[i, cv2.CC_STAT_AREA])
        if not (MIN_AREA_FRAC * total <= area <= MAX_AREA_FRAC * total):
            continue
        comp = (lab == i).astype(np.uint8) * 255
        comp = smooth(comp)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        out.append((quad_from_contour(c), "paper", cv2.contourArea(c)))
    return out


def candidate_quads(small, mask, gray):
    """Collect plausible page quads from three complementary sources."""
    total = float(small.shape[0] * small.shape[1])

    def add(contours, src, keep_n):
        out = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:keep_n]:
            area = cv2.contourArea(c)
            if not (MIN_AREA_FRAC * total <= area <= MAX_AREA_FRAC * total):
                continue
            out.append((quad_from_contour(c), src, area))
        return out

    out = paper_components(mask, total)

    cnts, _ = cv2.findContours(text_blob_mask(small), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    out += add(cnts, "text", 5)

    cnts, _ = cv2.findContours(edge_mask(gray), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    out += add(cnts, "edges", 5)

    # drop slivers / degenerate quads once, for every source
    kept = []
    for quad, src, area in out:
        d = side_lengths(quad)
        if min(d) < 8:
            continue
        if min(min(d[0], d[2]), min(d[1], d[3])) / max(max(d[0], d[2]),
                                                      max(d[1], d[3])) \
                < MIN_SIDE_RATIO:
            continue
        kept.append((quad, src, area))
    return kept


def detect_page(bgr):
    """Return (quad in full resolution, method, score) or (None, reason, score).

    Candidates are ranked cheaply first, then the best few are re-ranked by
    how well Tesseract can actually read them. Heuristics cannot tell a page
    from a sunlit desk with stripes, but OCR confidence can: a real page
    yields many confident words, a desk yields almost none.
    """
    H, W = bgr.shape[:2]
    s = DETECT_MAX / float(max(H, W))
    small = cv2.resize(bgr, (max(1, int(W * s)), max(1, int(H * s))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = paper_mask(small)
    # "paper-ish" = paper mask grown over the printed ink, for coverage tests
    grown = cv2.dilate(mask, np.ones((9, 9), np.uint8), 2)
    coverage = float(np.mean(mask > 0))

    # A page photographed edge to edge: the frame itself is the page.
    if coverage > 0.85:
        sc = page_score(small)
        if sc >= MIN_PAGE_SCORE:
            return full_frame_quad(bgr.shape), "full-frame", sc

    scored = []
    for quad, src, area in candidate_quads(small, mask, gray):
        pf = paper_fraction(grown, quad, 1.0)
        # Reject the frame itself: a quad covering almost everything is only a
        # page when the paper mask agrees that the frame is mostly paper.
        frame_frac = cv2.contourArea(quad) / float(small.shape[0] * small.shape[1])
        if frame_frac > 0.90 and coverage < 0.60:
            continue
        # Score on a crop taken from the full-resolution image: a small page
        # in the frame is illegible if it is only upscaled from the detector
        # copy, and OCR confidence is what decides between candidates.
        crop = warp_page(bgr, quad / s, max_side=SCORE_MAX)
        if crop is None:
            continue
        text = page_score(crop)
        if text < MIN_PAGE_SCORE:
            continue
        scored.append((0.60 * text + 0.40 * pf, quad, src, area, pf, crop))

    if not scored:
        return None, "failed", 0.0

    scored.sort(key=lambda t: t[0], reverse=True)
    shortlist = scored[:MAX_OCR_CANDIDATES]

    if HAS_TESS:
        results = []
        for _cheap, quad, src, area, pf, crop in shortlist:
            mean, chars = ocr_confidence(prep_ocr(crop, 900))
            q = mean * min(1.0, chars / 400.0)
            if q >= MIN_OCR_Q:
                results.append((q, pf, area, quad, src))
        if results:
            top_q = max(r[0] for r in results)
            # equal text quality -> the purest paper region wins
            near = [r for r in results if r[0] >= 0.90 * top_q]
            near.sort(key=lambda r: (r[1], r[2]), reverse=True)
            q, _pf, _area, quad, src = near[0]
            return quad / s, src, q

    # Fail safely: a heuristic-only candidate can be a table, book cover,
    # keyboard, or a small patch of text. Returning it may create a false
    # zoom/crop. If OCR is unavailable or cannot validate any candidate,
    # let the caller use the complete original frame instead.
    return None, "low-confidence", 0.0


# --------------------------------------------------------------- orientation
def prep_ocr(bgr, max_side=1100):
    """Grayscale the crop and bring its long side to max_side.

    Small pages are upscaled: glyphs only a few pixels tall are unreadable
    to Tesseract without it, and that is exactly the crop that then loses
    the candidate vote.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    long_side = max(h, w)
    if long_side > max_side:
        f = max_side / float(long_side)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    elif long_side < 0.8 * max_side:
        f = max_side / float(long_side)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return gray


def ocr_confidence(gray):
    """(mean word confidence, number of characters) from Tesseract."""
    d = pytesseract.image_to_data(gray, config="--psm 6", output_type=pytesseract.Output.DICT)
    confs, chars = [], 0
    for txt, conf in zip(d["text"], d["conf"]):
        t = txt.strip()
        if len(t) < 2:
            continue
        c = float(conf)
        if c < 0:
            continue
        confs.append(c)
        chars += len(t)
    if not confs:
        return 0.0, 0
    return float(np.mean(confs)), chars


def orientation_score(bgr):
    """Row-projection variance; high when text lines run horizontally."""
    gray = prep_ocr(bgr, 700)
    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)
    return float(np.var(binv.sum(axis=1, dtype=np.float64)))


def choose_orientation(bgr):
    """Pick k for np.rot90(bgr, k) so the page reads upright.

    Tesseract's orientation-and-script-detection pass was tried and dropped:
    on these photos it confidently reported 180 degrees for pages that were
    already upright. Reading the page at all four rotations and keeping the
    one OCR reads best is slower but was right far more often.
    """
    if HAS_TESS:
        best = (0, -1.0, 0.0)
        for k in range(4):
            mean, chars = ocr_confidence(prep_ocr(np.rot90(bgr, k)))
            sc = mean * min(1.0, chars / 400.0)
            if sc > best[1]:
                best = (k, sc, mean)
        if best[1] > 0:
            return best[0], "ocr", best[2]

        best = (0, -1.0, 0.0)
        for k in range(4):
            mean, chars = ocr_confidence(prep_ocr(np.rot90(bgr, k)))
            sc = mean * min(1.0, chars / 250.0)
            if sc > best[1]:
                best = (k, sc, mean)
        if best[1] > 0:
            return best[0], "ocr", best[2]

    base = orientation_score(bgr)
    for k in (1, 3):
        if orientation_score(np.rot90(bgr, k)) > base * 1.10:
            return k, "proj", 0.0
    return 0, "none", 0.0


# --------------------------------------------------------------------- deskew
def estimate_text_skew(gray, limit=8.0, step=0.5):
    """Angle maximising the variance of the horizontal projection profile."""
    small = gray
    if max(gray.shape) > 800:
        f = 800.0 / max(gray.shape)
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    binary = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 15)
    h, w = binary.shape
    scores = {}
    for ang in np.arange(-limit, limit + 1e-9, step):
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        rot = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST,
                             borderValue=0)
        scores[float(ang)] = float(np.var(rot.sum(axis=1, dtype=np.float64)))

    best_angle = max(scores, key=scores.get)
    zero = scores.get(0.0, 0.0)
    if zero > 0 and scores[best_angle] < 1.05 * zero:
        return 0.0
    return best_angle


def deskew(img, angle):
    if abs(angle) < 0.5:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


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


# ===== Streamlit app =====

BASE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE, "dataset", "original")
OUT_DIR = os.path.join(BASE, "gui_output")
FOLDER_FILE = os.path.join(OUT_DIR, "data_folder.txt")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SRC_DIR, exist_ok=True)

st.set_page_config(page_title="Document Enhancement", page_icon="📄", layout="wide")

GEOMETRY_HELP = {
    "auto": "Auto - crop the page, correct perspective and deskew",
    "perspective": "Perspective only - crop without deskew",
    "none": "None - enhance the whole photo without cropping",
}
STEP_MODES = ("auto", "on", "off")
DENOISE_MODES = ("auto", "none", "gaussian", "salt_pepper", "periodic")


def find_tesseract():
    """Return a working tesseract executable, or None."""
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    for root in (os.environ.get("ProgramFiles"),
                 os.environ.get("ProgramFiles(x86)"),
                 os.path.join(local, "Programs") if local else None,
                 local or None):
        if root:
            candidates.append(
                os.path.join(root, "Tesseract-OCR", "tesseract.exe"))
    return next((c for c in candidates if c and os.path.isfile(c)), None)


def use_tesseract(path):
    """Point both modules at the executable. Without one, page_extraction
    must not call OCR, otherwise every image fails to process."""
    if path:
        pytesseract.pytesseract.tesseract_cmd = path
    global HAS_TESS
    HAS_TESS = bool(path)
    return bool(path)


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))


def diagnose(before, after, noise_step):
    """List (problem, treatment, solved) from the pipeline measurements."""
    found = []
    kind = classify_noise(before)
    if kind != "none":
        name = {"gaussian": "Grain (Gaussian noise)",
                "salt_pepper": "Salt and pepper dots",
                "periodic": "Periodic stripes"}[kind]
        fix = {"gaussian": "non-local means", "salt_pepper": "median filter",
               "periodic": "frequency notch filter"}[kind]
        found.append((name, fix if noise_step else None,
                      classify_noise(after) != kind))
    checks = (
        ("Uneven lighting", "uneven", "clahe", "CLAHE",
         lambda m: m["uneven"] > T_UNEVEN),
        ("Low contrast", "contrast", "contrast_stretch", "contrast stretch",
         lambda m: m["contrast"] < T_CONTRAST),
        ("Blur", "sharpness", "unsharp", "unsharp mask",
         lambda m: m["sharpness"] < T_SHARP),
    )
    for name, _key, step, fix, bad in checks:
        if bad(before):
            found.append((name, step and fix, not bad(after)))
    return found


def is_rectified(path: str) -> bool:
    """Degraded copies are already cropped pages: skip page detection."""
    parts = Path(path).resolve().parts
    return "degraded" in parts or "page_crops" in parts


def ocr_once(gray: np.ndarray, lang: str) -> tuple[float, str, int, float]:
    """One Tesseract pass: (score, text, words, mean confidence)."""
    d = pytesseract.image_to_data(gray, lang=lang, config="--psm 3",
                                  output_type=pytesseract.Output.DICT)
    lines, confs, score = {}, [], 0.0
    for i, word in enumerate(d["text"]):
        word, conf = word.strip(), float(d["conf"][i])
        if not word or conf < 40:          # unsure words are mostly garbage
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lines.setdefault(key, []).append(word)
        confs.append(conf)
        if conf >= 60:
            score += conf * len(word)
    text, last = "", None
    for key, words in lines.items():       # blank line between paragraphs
        if last is not None:
            text += "\n\n" if key[:2] != last else "\n"
        text += " ".join(words)
        last = key[:2]
    return score, text, len(confs), float(np.mean(confs)) if confs else 0.0


def run_ocr(images: dict, lang: str) -> tuple[str, int, float, str]:
    """Read every version of the page and keep the best result."""
    prepared = {name: prep_ocr(img, 2200) for name, img in images.items()}
    results = [(*ocr_once(g, lang), name) for name, g in prepared.items()]
    best = max(results, key=lambda r: r[0])
    uneven = min(r[0] for r in results) < 0.9 * best[0]
    if best[3] < 75 or uneven:             # a version may be rotated or cut
        for name, g in prepared.items():
            for k in (1, 2, 3):
                turned = np.ascontiguousarray(np.rot90(g, k))
                results.append((*ocr_once(turned, lang), f"{name}, rotated {k * 90}°"))
        best = max(results, key=lambda r: r[0])
    return best[1], best[2], best[3], best[4]


def default_folder() -> str:
    try:
        saved = Path(FOLDER_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        saved = ""
    return saved if list_images(saved) else SRC_DIR


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError("Could not read this file as an image.")
    return img


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    f = max_side / max(img.shape[:2])
    return img if f >= 1 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def build_options() -> dict:
    sb = st.sidebar
    sb.header("Processing options")
    o = {}
    o["geometry"] = sb.selectbox("Geometry correction", list(GEOMETRY_HELP),
                                 format_func=GEOMETRY_HELP.get)
    o["orient"] = sb.checkbox("Auto-rotate by text direction (90°)", True)
    o["mode"] = sb.selectbox("Output mode", ["grayscale", "binary"],
                             help="binary = black and white scan")
    o["threshold"] = sb.selectbox("Threshold method (binary only)", ["sauvola", "otsu", "adaptive"],
                                  disabled=o["mode"] != "binary")
    with sb.expander("Enhancement (auto = chosen from image analysis)"):
        o["clahe"] = st.selectbox("Shadow / lighting correction (CLAHE)", STEP_MODES)
        o["denoise"] = st.selectbox("Noise reduction", DENOISE_MODES)
        o["stretch"] = st.selectbox("Contrast stretch", STEP_MODES)
        o["unsharp"] = st.selectbox("Sharpen (unsharp mask)", STEP_MODES)
        o["brightness"] = st.slider("Brightness offset", -100, 100, 0)
        o["gain"] = st.slider("Contrast gain", 0.5, 2.0, 1.0, 0.05)
    o["max_side"] = sb.select_slider("Max output size (px, longest side)",
                                     [1200, 1600, 2000, 2400, 3200], 2400)
    return o


def process(bgr: np.ndarray, o: dict, rectified: bool, has_ocr: bool) -> dict:
    """Same steps as the desktop GUI, using the existing pipeline modules."""
    start = time.perf_counter()
    page, overlay, log, warnings = bgr, bgr.copy(), [], []
    if rectified:
        log.append("Already a rectified page - detection skipped")
    elif o["geometry"] != "none":
        quad, method, _score = detect_page(bgr)
        warped = None if quad is None else warp_page(bgr, quad)
        if warped is None or warped.size == 0:
            warnings.append(f"Page not verified ({method}) - used the full photo.")
        else:
            page = warped
            cv2.polylines(overlay, [np.int32(quad)], True, (0, 200, 255),
                          max(3, max(bgr.shape[:2]) // 300))
            log.append(f"Page detected ({method})")
            if o["orient"]:
                k = choose_orientation(page)[0]
                if k:
                    page = np.rot90(page, k).copy()
                log.append(f"Rotated {k * 90} degrees")
            if o["geometry"] == "auto":
                angle = estimate_text_skew(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY))
                page = deskew(page, angle)
                log.append(f"Skew corrected {angle:+.1f} degrees")
    geometry_time = time.perf_counter() - start

    force = {key: o[key] == "on" for key in ("clahe", "stretch", "unsharp") if o[key] != "auto"}
    if o["denoise"] != "auto":
        force["denoise"] = None if o["denoise"] == "none" else o["denoise"]
    gray, binary, steps, before, after = enhance_page(page, force_steps=force or None)

    if o["gain"] != 1.0 or o["brightness"]:
        gray = np.clip(gray.astype(np.float32) * o["gain"] + o["brightness"], 0, 255).astype(np.uint8)
        binary = sauvola(gray)
        after = measure(gray)
    if o["mode"] == "binary":
        if o["threshold"] == "otsu":
            binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        elif o["threshold"] == "adaptive":
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 31, 15)
    output = limit_size(binary if o["mode"] == "binary" else gray, o["max_side"])

    if not has_ocr and o["geometry"] != "none" and not rectified:
        warnings.append("Tesseract not found: page cropping and rotation need it. "
                        "Install it, then restart the app.")
    total = time.perf_counter() - start
    return {"processed": output, "overlay": overlay, "log": log, "warnings": warnings,
            "steps": steps, "before": before, "after": after, "mode": o["mode"],
            "timings": {"geometry": geometry_time, "enhancement": total - geometry_time},
            "total": total}


def problems(res: dict) -> list[str]:
    noise_step = any(s.startswith("denoise") for s in res["steps"])
    return [f"{name}: {'fixed' if solved else 'still visible' if fix else 'not treated'}"
            for name, fix, solved in diagnose(res["before"], res["after"], noise_step)]


def main() -> None:
    st.title("📄 Intelligent Document Image Enhancement")
    st.caption("Detect the page, correct perspective and skew, then enhance readability. "
               "Note: curved or folded pages are not flattened.")
    has_ocr = use_tesseract(find_tesseract())
    opts = build_options()
    sb = st.sidebar
    sb.header("Input")
    source = sb.radio("Image source", ["Select from dataset", "Upload image"])
    data, name, path = None, None, None
    if source == "Upload image":
        up = sb.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
        if up is not None:
            data, name = up.getvalue(), up.name
    else:
        folder = sb.text_input("Dataset folder", default_folder()).strip().strip('"')
        files = list_images(folder)
        if not files:
            sb.warning("No images found. Paste the path of your dataset folder above.")
        else:
            Path(FOLDER_FILE).write_text(folder, encoding="utf-8")
            name = sb.selectbox(f"Dataset image ({len(files)})", files)
            path = os.path.join(folder, name)
            try:
                data = Path(path).read_bytes()
            except OSError as exc:
                st.error(f"Cannot read {name}: {exc}")
    fmt = sb.radio("Download format", ["JPG", "PNG"], horizontal=True)
    save_copy = sb.checkbox("Also save a copy to gui_output", True)
    run = sb.button("Process Image", type="primary", disabled=data is None, width="stretch")

    if data is None:
        st.info("Choose an image from the dataset or upload your own, then press **Process Image**.")
        return
    try:
        original = decode(data)
    except ValueError as exc:
        st.error(f"❌ {exc}")
        return

    key = (name, hash(data))
    if run:
        try:
            with st.spinner("Processing..."):
                rectified = bool(path) and is_rectified(path)
                res = process(original, opts, rectified, has_ocr)
            st.session_state["result"], st.session_state["result_key"] = res, key
            if save_copy:
                target = os.path.join(OUT_DIR, f"{Path(name).stem}_enhanced.{fmt.lower()}")
                cv2.imencode(f".{fmt.lower()}", res["processed"])[1].tofile(target)
        except Exception as exc:                                   # noqa: BLE001
            st.error(f"❌ Error while processing: {type(exc).__name__}: {exc}")
            st.session_state.pop("result", None)

    res = st.session_state.get("result") if st.session_state.get("result_key") == key else None
    preview = limit_size(original, 1400)[:, :, ::-1]
    tabs = st.tabs(["Original", "Processed", "Before / After", "Details", "Text (OCR)"])
    with tabs[0]:
        st.image(preview, caption=f"Original: {name}", width="stretch")
    if res is None:
        for t in tabs[1:]:
            t.info("Press **Process Image** to see the result.")
        return

    with tabs[1]:
        st.image(res["processed"], caption="Processed image", width="stretch")
    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.image(limit_size(res["overlay"], 1400)[:, :, ::-1],
                 caption="Before (detected page outlined)", width="stretch")
        c2.image(res["processed"], caption="After", width="stretch")
    with tabs[3]:
        st.write("**Pipeline log**")
        for m in res["log"]:
            st.write("•", m)
        st.write("**Applied:**", ", ".join(res["steps"]) or "-")
        st.dataframe(pd.DataFrame({"stage": list(res["timings"]),
                                   "seconds": [round(v, 3) for v in res["timings"].values()]}),
                     hide_index=True)
        keys = list(res["before"])
        st.write("**No-reference indicators** (before = geometry-corrected only)")
        st.dataframe(pd.DataFrame({"indicator": keys,
                                   "before": [round(float(res["before"][k]), 3) for k in keys],
                                   "after": [round(float(res["after"][k]), 3) for k in keys]}),
                     hide_index=True)

    with tabs[4]:
        if not has_ocr:
            st.warning("Install Tesseract to read text: "
                       "winget install -e --id UB-Mannheim.TesseractOCR")
        else:
            langs = [c for c in pytesseract.get_languages() if c != "osd"]
            names = {"eng": "English", "ara": "Arabic", "ara+eng": "Arabic + English"}
            if "ara" in langs and "eng" in langs:
                langs.append("ara+eng")
            lang = st.selectbox("Text language", langs, format_func=lambda c: names.get(c, c),
                                index=langs.index("eng") if "eng" in langs else 0)
            if st.button("Run OCR"):
                try:
                    with st.spinner("Reading text (may take a minute)..."):
                        versions = {"processed": res["processed"], "original photo": original}
                        res["ocr"] = run_ocr(versions, lang)
                except Exception as exc:                           # noqa: BLE001
                    st.error(f"❌ OCR failed: {exc}")
        if "ocr" in res:
            text, words, conf, used = res["ocr"]
            st.caption(f"{words} words, mean confidence {conf:.1f}, read from: {used}")
            if conf < 75:
                st.warning("Low confidence: check the text, or retake the photo "
                           "closer, flat and in even light.")
            st.text_area("Recognised text", text or "(no text recognised)", height=350)
            st.download_button("⬇️ Download text", text, file_name=f"{Path(name).stem}.txt")

    for w in res["warnings"]:
        st.warning("⚠️ " + w)
    found = problems(res)
    if found:
        st.info("**Problems found**\n\n" + "\n".join(f"- {p}" for p in found))
    else:
        st.success("✅ No problems above the thresholds")
    m1, m2, m3 = st.columns(3)
    m1.metric("Processing time", f"{res['total']:.2f} s")
    m2.metric("Output size", f"{res['processed'].shape[1]}×{res['processed'].shape[0]} px")
    m3.metric("Output mode", res["mode"])
    st.download_button(f"⬇️ Download processed image ({fmt})",
                       cv2.imencode(f".{fmt.lower()}", res["processed"])[1].tobytes(),
                       file_name=f"{Path(name).stem}_enhanced.{fmt.lower()}",
                       mime="image/jpeg" if fmt == "JPG" else "image/png", type="primary")


if __name__ == "__main__":
    if get_script_run_ctx() is None:        # started with "python app.py" or VS Code Run
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)])
    else:
        main()
