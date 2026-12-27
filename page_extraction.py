"""
Page detection, cropping, perspective correction and text deskew.

The captured pages sit inside cluttered scenes (keyboard, desk, grass, gravel,
carpet), so every later step (thresholding, OCR) needs the page isolated first.

Two design choices matter here:

* Candidates come from a *paper mask* (locally bright + desaturated), not from
  raw edges. Edge-based quads kept locking onto the desk/wall boundary.
* The warp maps the quad in the order the contour produced it. Sorting corners
  with the usual sum/difference trick reflects the image when a page is
  rotated past 45 degrees (the text came out mirrored), so corner ordering is
  avoided entirely and rotation is fixed afterwards by OCR.

Usage:
    python page_extraction.py                    # all images
    python page_extraction.py 1_1.jpg 15_1.jpg   # specific files
    python page_extraction.py --viz 1_1.jpg      # save detection overlays

Outputs:
    page_crops/<name>.png                 warped, upright, deskewed page
    page_crops/<name>_detected.jpg        overlay of the accepted quad
    page_crops/extraction_report.csv
    analysis/extraction_grid.jpg          overlay + crop pairs for review
"""

import csv
import os
import re
import sys

import cv2
import numpy as np

try:
    from pytesseract import Output
    import pytesseract
    for _p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
               r"C:\Users\fares\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            break
    HAS_TESS = True
except Exception:                                   # pragma: no cover
    HAS_TESS = False

BASE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_DATA = os.path.join(BASE, "dataset", "original")
SRC_DIR = _LOCAL_DATA if os.path.isdir(_LOCAL_DATA) else r"C:\Users\fares\Downloads\original_extracted\original"
OUT_DIR = os.path.join(BASE, "page_crops")
GRID_DIR = os.path.join(BASE, "analysis")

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
    d = pytesseract.image_to_data(gray, config="--psm 6", output_type=Output.DICT)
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


# ----------------------------------------------------------------------- main
def process(path, viz=False):
    base = {"file": os.path.basename(path), "status": "ok", "method": "",
            "score": 0.0, "area_frac": 0.0, "rot90": 0, "rot_src": "",
            "rot_conf": 0.0, "skew_deg": 0.0, "out": ""}

    bgr = cv2.imread(path)
    if bgr is None:
        base.update(status="unreadable")
        return base

    quad, method, score = detect_page(bgr)
    name = os.path.splitext(os.path.basename(path))[0]

    if quad is None:
        base.update(status="no_page", method=method, score=round(score, 3))
        return base

    crop = warp_page(bgr, quad)
    if crop is None:
        base.update(status="no_page", method=method, score=round(score, 3))
        return base

    k, source, oconf = choose_orientation(crop)
    if k:
        crop = np.rot90(crop, k).copy()
    angle = estimate_text_skew(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    crop = deskew(crop, angle)

    out_path = os.path.join(OUT_DIR, name + ".png")
    cv2.imwrite(out_path, crop)

    if viz:
        vis = bgr.copy()
        cv2.polylines(vis, [np.round(quad).astype(np.int32)], True,
                      (0, 255, 0), 6)
        f = min(1.0, 1000.0 / max(vis.shape[:2]))
        if f < 1.0:
            vis = cv2.resize(vis, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT_DIR, name + "_detected.jpg"), vis)

    base.update(method=method, score=round(score, 3),
                area_frac=round(float(cv2.contourArea(quad.astype(np.float32))) /
                                float(bgr.shape[0] * bgr.shape[1]), 3),
                rot90=k, rot_src=source, rot_conf=round(oconf, 2),
                skew_deg=round(angle, 2), out=os.path.basename(out_path))
    return base


def make_grid(rows, cell=300, limit=12):
    """Overlay + crop pairs so detection can be judged at a glance."""
    picks = [r for r in rows if r["status"] == "ok"][:limit]
    if not picks:
        return
    tiles = []
    for r in picks:
        stem = os.path.splitext(r["file"])[0]
        crop = cv2.imread(os.path.join(OUT_DIR, r["out"]))
        over = cv2.imread(os.path.join(OUT_DIR, stem + "_detected.jpg"))
        if crop is None or over is None:
            continue
        row = []
        for img in (over, crop):
            row.append(cv2.resize(img, (cell, cell),
                                  interpolation=cv2.INTER_AREA))
        tiles.append(np.hstack(row))

    if not tiles:
        return
    blank = np.zeros_like(tiles[0])
    while len(tiles) < limit:
        tiles.append(blank)
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, limit, 2)])
    os.makedirs(GRID_DIR, exist_ok=True)
    out = os.path.join(GRID_DIR, "extraction_grid.jpg")
    cv2.imwrite(out, grid)
    print(f"Wrote {out}")


def main():
    args = [a for a in sys.argv[1:]]
    viz = "--viz" in args
    args = [a for a in args if a != "--viz"]

    os.makedirs(OUT_DIR, exist_ok=True)
    if not args:
        viz = True          # full runs keep the overlays for review

    if args:
        files = [os.path.join(SRC_DIR, a) for a in args]
    else:
        files = sorted(os.path.join(SRC_DIR, f)
                       for f in os.listdir(SRC_DIR)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".jfif")))

    print(f"Processing {len(files)} image(s)")
    rows = []
    for i, p in enumerate(files, 1):
        r = process(p, viz=viz)
        rows.append(r)
        print(f"  [{i:>3}/{len(files)}] {r['file']:<12} {r['status']:<8} "
              f"{r['method']:<10} score={r['score']:.2f} "
              f"area={r['area_frac']:.3f} rot={r['rot90'] * 90:>3}deg "
              f"({r['rot_src'] or '-'}) skew={r['skew_deg']:+.1f}")
        if i % 25 == 0:
            print("  ...")

    if not args:
        report = os.path.join(OUT_DIR, "extraction_report.csv")
        with open(report, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {report}")
        make_grid(rows)

    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\nSummary: ok {ok}/{len(rows)}, "
          f"no_page {sum(r['status'] == 'no_page' for r in rows)}, "
          f"unreadable {sum(r['status'] == 'unreadable' for r in rows)}")
    return rows


if __name__ == "__main__":
    main()
