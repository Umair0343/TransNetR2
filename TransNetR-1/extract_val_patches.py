"""Pre-extract validation tiles to disk (run ONCE).

Tiles each full 3000x3000 val image into a complete grid of 512x512 windows with
10% overlap (uniform for ALL classes), and saves each window + its mask window so
the WHOLE image is covered.

Writes:
    val_patches/<CLASS>/images/<name>_r{row}_c{col}.png   (512x512)
    val_patches/<CLASS>/masks/<name>_r{row}_c{col}.png    (512x512)
    val_patches/index.csv   (image_path, label_path, name, task_id, scale_id, source_name, row, col, top, left)

Training reads index.csv via dataset.PatchFolderDataset, which resizes each 512
window to the model's 256 input on load.

Run:
    python extract_val_patches.py
"""
import os
import csv
import cv2
from tqdm import tqdm

from dataset import read_rows
from prompts import CLASS_NAMES

VAL_CSV = "val_list.csv"
OUT_ROOT = "val_patches"

TILE = 512            # window size, uniform for all classes
OVERLAP = 0.10        # 10% overlap between adjacent windows
SAVE_SIZE = 512       # size to save each patch at (set to 256 to save ~4x less disk)

# If the CSV's absolute paths don't resolve locally:
#   path_replace = ("/media/iml1/umair/reconstructed_HATs_data", "/your/local/root")
path_replace = None

# task_id -> output folder name. To match raw data tags use ["dt","pt","cap","tuft","art","ptc"].
FOLDER_NAMES = list(CLASS_NAMES)

STEP = int(round(TILE * (1 - OVERLAP)))   # stride between windows


def starts(length, tile, step):
    """Top/left start positions covering `length` with `tile` windows at `step`
    stride; the final window is aligned to the edge so the whole axis is covered."""
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile + 1, step))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def tile_image(image_rgb, mask, tile, step):
    h, w = mask.shape[:2]
    ph, pw = max(tile - h, 0), max(tile - w, 0)      # pad only if image smaller than tile
    if ph or pw:
        image_rgb = cv2.copyMakeBorder(image_rgb, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        h, w = mask.shape[:2]
    for r, top in enumerate(starts(h, tile, step)):
        for c, left in enumerate(starts(w, tile, step)):
            yield r, c, top, left, image_rgb[top:top + tile, left:left + tile], mask[top:top + tile, left:left + tile]


def main():
    rows = read_rows(VAL_CSV)
    for fn in FOLDER_NAMES:
        os.makedirs(f"{OUT_ROOT}/{fn}/images", exist_ok=True)
        os.makedirs(f"{OUT_ROOT}/{fn}/masks", exist_ok=True)

    index = []
    for row in tqdm(rows, total=len(rows)):
        img_path, mask_path = row["image_path"], row["label_path"]
        if path_replace:
            img_path = img_path.replace(path_replace[0], path_replace[1])
            mask_path = mask_path.replace(path_replace[0], path_replace[1])
        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])

        image_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        full_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image_bgr is None or full_mask is None:
            print(f"skip (unreadable): {img_path}")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        folder = FOLDER_NAMES[task_id]
        src = os.path.splitext(row["name"])[0]

        for r, c, top, left, timg, tmsk in tile_image(image_rgb, full_mask, TILE, STEP):
            if SAVE_SIZE != TILE:
                timg = cv2.resize(timg, (SAVE_SIZE, SAVE_SIZE), interpolation=cv2.INTER_AREA)
                tmsk = cv2.resize(tmsk, (SAVE_SIZE, SAVE_SIZE), interpolation=cv2.INTER_NEAREST)
            tname = f"{src}_r{r}_c{c}"
            ip = f"{OUT_ROOT}/{folder}/images/{tname}.png"
            mp = f"{OUT_ROOT}/{folder}/masks/{tname}.png"
            cv2.imwrite(ip, cv2.cvtColor(timg, cv2.COLOR_RGB2BGR))
            cv2.imwrite(mp, tmsk)
            index.append([ip, mp, tname, task_id, scale_id, src, r, c, top, left])

    with open(f"{OUT_ROOT}/index.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["image_path", "label_path", "name", "task_id", "scale_id", "source_name", "row", "col", "top", "left"])
        w.writerows(index)

    print(f"Extracted {len(index)} tiles ({TILE}px, {int(OVERLAP*100)}% overlap) "
          f"from {len(rows)} val images -> {OUT_ROOT}/  (index.csv written)")


if __name__ == "__main__":
    main()
