"""
Real dataset analysis for the Computer Vision Final Project.

Measures ACTUAL degradations present in the captured page photos:
  - resolution / aspect ratio
  - brightness and contrast
  - sharpness (blur)
  - noise level (robust estimate)
  - illumination unevenness (shadows)
  - skew (text-line angle)

Outputs (written to ./analysis):
  - dataset_metrics.csv   : one row per image
  - dataset_report.md     : summary report
  - sample_grid.jpg       : contact sheet for documentation
"""

import os
import csv
import math
import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_DATA = os.path.join(_HERE, "dataset", "original")
DATA_DIR = _LOCAL_DATA if os.path.isdir(_LOCAL_DATA) else r"C:\Users\fares\Downloads\original_extracted\original"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
os.makedirs(OUT_DIR, exist_ok=True)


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


def estimate_dominant_edge_angle(gray):
    """Dominant orientation of near-horizontal edges (rough rotation proxy).

    NOTE: this is measured on the whole frame, so in cluttered photos it
    often follows the page border or a nearby object, not the text lines.
    True text skew must be measured AFTER page detection and cropping.
    """
    small = gray
    if max(gray.shape) > 900:
        s = 900.0 / max(gray.shape)
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=max(40, small.shape[1] // 8), maxLineGap=6)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        if abs(ang) <= 45:
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def analyze(path):
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    p5, p95 = np.percentile(gray, [5, 95])
    contrast = float(p95 - p5)
    std = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise = estimate_noise_sigma(gray)
    uneven = illumination_unevenness(gray)
    edge_angle = estimate_dominant_edge_angle(gray)

    tags = []
    if contrast < 110 or std < 45:
        tags.append("low_contrast")
    if uneven > 0.55:
        tags.append("uneven_lighting/shadows")
    if sharpness < 120:
        tags.append("blur")
    if noise > 7.0:
        tags.append("noise")
    if abs(edge_angle) > 2.0:
        tags.append("skew/perspective")

    return {
        "file": os.path.basename(path),
        "width": w,
        "height": h,
        "brightness": round(float(gray.mean()), 1),
        "contrast_p95_p5": round(contrast, 1),
        "std": round(std, 1),
        "sharpness_lapvar": round(sharpness, 1),
        "noise_sigma": round(noise, 2),
        "illumination_unevenness": round(uneven, 3),
        "edge_angle_deg": round(edge_angle, 2),
        "tags": ";".join(tags),
    }


def main():
    files = sorted(
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".jfif"))
    )
    print(f"Found {len(files)} images in {DATA_DIR}")

    rows = []
    for i, p in enumerate(files, 1):
        r = analyze(p)
        if r:
            rows.append(r)
        if i % 25 == 0:
            print(f"  analyzed {i}/{len(files)}")

    if not rows:
        print("No images could be analyzed.")
        return

    csv_path = os.path.join(OUT_DIR, "dataset_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")

    n = len(rows)
    counts = {
        "low_contrast": sum("low_contrast" in r["tags"] for r in rows),
        "uneven_lighting/shadows": sum("uneven_lighting/shadows" in r["tags"] for r in rows),
        "blur": sum("blur" in r["tags"] for r in rows),
        "noise": sum("noise" in r["tags"] for r in rows),
        "skew/perspective": sum("skew/perspective" in r["tags"] for r in rows),
    }
    clean = sum(1 for r in rows if not r["tags"])

    widths = [r["width"] for r in rows]
    heights = [r["height"] for r in rows]

    lines = []
    lines.append("# Dataset Analysis Report")
    lines.append("")
    lines.append(f"Source folder: `{DATA_DIR}`")
    lines.append("")
    lines.append(f"- Images analyzed: **{n}**")
    if len(set(zip(widths, heights))) == 1:
        lines.append(f"- Resolution: **{widths[0]}x{heights[0]}** px (uniform)")
    else:
        lines.append(f"- Resolution range: **{min(widths)}x{min(heights)}** to "
                     f"**{max(widths)}x{max(heights)}** px")
    lines.append(f"- Images with no detected issue: **{clean}**")
    lines.append("")
    lines.append("## Detected degradation counts")
    lines.append("")
    lines.append("| Degradation | Images | Share |")
    lines.append("|---|---|---|")
    for k, v in counts.items():
        lines.append(f"| {k} | {v} | {100.0 * v / n:.1f}% |")
    lines.append("")
    lines.append("## Per-image metrics (first 20 rows)")
    lines.append("")
    lines.append("| file | size | contrast | sharpness | noise | uneven | edge angle | tags |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows[:20]:
        lines.append(
            f"| {r['file']} | {r['width']}x{r['height']} | {r['contrast_p95_p5']} | "
            f"{r['sharpness_lapvar']} | {r['noise_sigma']} | "
            f"{r['illumination_unevenness']} | {r['edge_angle_deg']} | {r['tags'] or '-'} |"
        )
    lines.append("")
    lines.append(f"Full metrics: `analysis/dataset_metrics.csv`")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Images are real camera captures of pages placed in cluttered scenes "
                 "(desk, grass, gravel). The page is only part of the frame, so a page "
                 "detection + cropping step is required before enhancement.")
    lines.append("- Thresholds are heuristics; verify visually before citing them in the report.")
    lines.append("- `edge_angle_deg` is the dominant near-horizontal edge orientation of the "
                 "whole frame. In cluttered photos it often follows the page border or a "
                 "nearby object, so it is only a rough rotation proxy. Real text skew must be "
                 "measured after page detection and cropping.")

    report_path = os.path.join(OUT_DIR, "dataset_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {report_path}")

    # Contact sheet
    sample = rows[:: max(1, len(rows) // 12)][:12]
    thumbs = []
    for r in sample:
        img = cv2.imread(os.path.join(DATA_DIR, r["file"]))
        if img is None:
            continue
        img = cv2.resize(img, (320, 320), interpolation=cv2.INTER_AREA)
        cv2.putText(img, r["file"], (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, cv2.LINE_AA)
        thumbs.append(img)
    if thumbs:
        while len(thumbs) < 12:
            thumbs.append(np.zeros_like(thumbs[0]))
        grid = np.vstack([np.hstack(thumbs[i:i + 3]) for i in range(0, 12, 3)])
        grid_path = os.path.join(OUT_DIR, "sample_grid.jpg")
        cv2.imwrite(grid_path, grid)
        print(f"Wrote {grid_path}")

    print("\nSummary")
    for k, v in counts.items():
        print(f"  {k}: {v}/{n}")
    print(f"  clean: {clean}/{n}")


if __name__ == "__main__":
    main()
