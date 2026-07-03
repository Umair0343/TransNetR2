"""Diagnostic: does a whole structure fit in a native-256 window, or do you need
the 512-window (resized to 256) for context?

For a few sample images per class it centers on the largest labeled structure and
saves a side-by-side comparison:

    crop_check/<CLASS>/<name>.png   =   [ 256-native | 512->256 ]   (mask outline in green)

Then open crop_check/CAP/ and crop_check/TUFT/ and ask: does the WHOLE glomerulus
fit inside the LEFT (256-native) panel?
  - fits            -> all-256 is safe (simpler, no resize round-trip)
  - gets cut off    -> keep 512->256 for the big classes (context matters)

Run:
    python check_crop_size.py
"""
import os
import numpy as np
import cv2

from dataset import read_rows
from utils import create_dir
from prompts import CLASS_NAMES

CSV = "val_list.csv"
N_PER_CLASS = 3
OUT = "crop_check"
path_replace = None


def centered_window(arr, cy, cx, size):
    h, w = arr.shape[:2]
    top = int(np.clip(cy - size // 2, 0, max(h - size, 0)))
    left = int(np.clip(cx - size // 2, 0, max(w - size, 0)))
    win = arr[top:top + size, left:left + size]
    ph, pw = size - win.shape[0], size - win.shape[1]
    if ph > 0 or pw > 0:
        val = (255, 255, 255) if arr.ndim == 3 else 0
        win = cv2.copyMakeBorder(win, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=val)
    return win


def overlay(img_bgr, mask):
    m = (mask >= 127).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = img_bgr.copy()
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)   # green outline
    return out


def main():
    rows = read_rows(CSV)
    for name in CLASS_NAMES:
        create_dir(f"{OUT}/{name}")

    seen = {tid: 0 for tid in range(len(CLASS_NAMES))}
    for row in rows:
        tid = int(row["task_id"])
        if seen[tid] >= N_PER_CLASS:
            continue

        img_path, mask_path = row["image_path"], row["label_path"]
        if path_replace:
            img_path = img_path.replace(path_replace[0], path_replace[1])
            mask_path = mask_path.replace(path_replace[0], path_replace[1])
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue

        b = (mask >= 127).astype(np.uint8)
        n, lbl, stats, cent = cv2.connectedComponentsWithStats(b)
        if n <= 1:
            continue                                   # no structure in this image, skip
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cy, cx = cent[big][1], cent[big][0]

        # left: 256 native (no resize)
        left = overlay(centered_window(img, cy, cx, 256), centered_window(mask, cy, cx, 256))
        # right: 512 native -> resized to 256
        r_img = cv2.resize(centered_window(img, cy, cx, 512), (256, 256), interpolation=cv2.INTER_AREA)
        r_mask = cv2.resize(centered_window(mask, cy, cx, 512), (256, 256), interpolation=cv2.INTER_NEAREST)
        right = overlay(r_img, r_mask)

        cv2.putText(left, "256-native", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(right, "512->256", (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        bar = np.full((256, 8, 3), 255, np.uint8)
        panel = np.concatenate([left, bar, right], axis=1)

        name = os.path.splitext(row["name"])[0]
        cv2.imwrite(f"{OUT}/{CLASS_NAMES[tid]}/{name}.png", panel)
        seen[tid] += 1
        if all(v >= N_PER_CLASS for v in seen.values()):
            break

    print("Saved comparisons -> crop_check/<class>/  (LEFT = 256 native, RIGHT = 512->256)")
    print("Check CAP/ and TUFT/: does the whole glomerulus fit in the LEFT panel?")


if __name__ == "__main__":
    main()
