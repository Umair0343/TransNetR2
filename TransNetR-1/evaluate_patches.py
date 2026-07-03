"""Per-patch validation evaluation (NO stitching).

Loads the pre-extracted val patches (val_patches/index.csv), runs the model on each
512 tile independently, and reports per-class Dice averaged over patches -- the same
thing the training-time validation prints, but standalone on a saved checkpoint.

This is patch-level Dice (the convention Omni-Seg/PrPSeg report). Note: it includes
all grid tiles, so background-only tiles the model correctly leaves empty score ~1.0
-> this reads higher than a stitched whole-slide score.

Run:
    python evaluate_patches.py
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from model_512 import Model
from utils import seeding, calculate_metrics
from dataset import PatchFolderDataset
from prompts import CLASS_NAMES

INDEX_CSV = "val_patches/index.csv"
CHECKPOINT = "files/checkpoint.pth"
PATCH_SIZE = 512
path_replace = None


if __name__ == "__main__":
    seeding(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    ds = PatchFolderDataset(INDEX_CSV, path_replace=path_replace, patch_size=PATCH_SIZE)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)

    per_class = {t: [0.0, 0] for t in range(len(CLASS_NAMES))}   # tid -> [dice_sum, count]
    with torch.no_grad():
        for x, y, w, task_id, scale_id in loader:
            x = x.to(device, dtype=torch.float32)
            tid = task_id.to(device, dtype=torch.long)
            sid = scale_id.to(device, dtype=torch.long)
            y_pred = model(x, tid, sid)                       # matches run_epoch (no sigmoid before threshold)

            for j, (yt, yp) in enumerate(zip(y, y_pred)):
                dice = calculate_metrics(yt, yp)[1]           # score[1] = Dice
                t = int(task_id[j])
                per_class[t][0] += dice
                per_class[t][1] += 1

    print("Per-patch per-class Dice (no stitch):")
    dices = []
    for t in range(len(CLASS_NAMES)):
        dice_sum, count = per_class[t]
        if count > 0:
            d = dice_sum / count
            dices.append(d)
            print(f"  {CLASS_NAMES[t]:4s}: {d:.4f}  (n={count})")
        else:
            print(f"  {CLASS_NAMES[t]:4s}: n/a")
    if dices:
        print(f"  {'Mean':4s}: {np.mean(dices):.4f}")
