"""Full-image per-class evaluation (run separately on a trained checkpoint).

For each row in EVAL_CSV, predict the ENTIRE 3000x3000 image by tiling it at the
class's training scale (predict_full.predict_full_image: 512-window->256 for
DT/PT/CAP/TUFT/VES, 256 for PTC), stitch the tiles back to full resolution, then
compute IMAGE-LEVEL Dice/Jaccard against the full mask. Reports per-class means.

Image-level (stitch-then-score), NOT per-tile averaging -- so empty background
tiles don't inflate the score.

Run:
    python evaluate_full.py
"""
import os
import numpy as np
import cv2
from tqdm import tqdm
import torch

from model_512 import Model
from utils import create_dir, seeding
from dataset import read_rows
from predict_full import predict_full_image
from prompts import CLASS_NAMES

# ------------------------ config ------------------------
EVAL_CSV = "val_list.csv"          # <-- set this to your val/test CSV of full 3000x3000 images
CHECKPOINT = "files/checkpoint.pth"
path_replace = None                # e.g. ("/media/iml1/.../reconstructed_HATs_data", "/local/root")
SAVE_MASKS = False                 # True also saves stitched masks under SAVE_ROOT/<class>/
SAVE_ROOT = "predicted_images"
# --------------------------------------------------------


def dice_jac(pred, gt):
    """Image-level Dice and Jaccard on full-size binary masks (0/255 in)."""
    pred = (pred > 127).astype(np.float64).ravel()
    gt = (gt > 127).astype(np.float64).ravel()
    inter = (pred * gt).sum()
    dice = (2 * inter + 1e-15) / (pred.sum() + gt.sum() + 1e-15)
    union = pred.sum() + gt.sum() - inter
    jac = (inter + 1e-15) / (union + 1e-15)
    return dice, jac


if __name__ == "__main__":
    seeding(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    rows = read_rows(EVAL_CSV)
    if SAVE_MASKS:
        for name in CLASS_NAMES:
            create_dir(f"{SAVE_ROOT}/{name}")

    # tid -> [dice_sum, jac_sum, count]
    per_class = {tid: [0.0, 0.0, 0] for tid in range(len(CLASS_NAMES))}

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

        pred = predict_full_image(model, image_rgb, task_id, scale_id, device)   # full-size, 0/255
        if full_mask.shape != pred.shape:
            full_mask = cv2.resize(full_mask, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)

        d, j = dice_jac(pred, full_mask)
        per_class[task_id][0] += d
        per_class[task_id][1] += j
        per_class[task_id][2] += 1

        if SAVE_MASKS:
            name = os.path.splitext(row["name"])[0]
            cv2.imwrite(f"{SAVE_ROOT}/{CLASS_NAMES[task_id]}/{name}.png", pred)

    print("\nFull-image per-class results:")
    dices, jacs = [], []
    for tid in range(len(CLASS_NAMES)):
        dice_sum, jac_sum, count = per_class[tid]
        if count > 0:
            dm, jm = dice_sum / count, jac_sum / count
            dices.append(dm)
            jacs.append(jm)
            print(f"  {CLASS_NAMES[tid]:4s}: Dice {dm:1.4f}  Jaccard {jm:1.4f}  (n={count})")
        else:
            print(f"  {CLASS_NAMES[tid]:4s}: n/a")
    if dices:
        print(f"  {'Mean':4s}: Dice {np.mean(dices):1.4f}  Jaccard {np.mean(jacs):1.4f}")
