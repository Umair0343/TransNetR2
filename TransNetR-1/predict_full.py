"""Predict on full 3000x3000 validation images by sliding-window tiling.

For each validation row: load the whole image, tile it, resize each tile to the
model's 256 input, predict with that image's (task_id, scale_id), then stitch the
tile predictions back into a full-resolution mask.

Tiles are taken at the class's NATIVE crop size (patch_sampling.CLASS_CONFIG['crop'],
512 for most classes, 256 for PTC) and resized to 256 -> this matches the effective
scale each class was trained at.

Outputs:
    predicted_images/<CLASS_NAME>/<name>.png   (full-size stitched binary mask)

Run:
    python predict_full.py
"""
import os
import numpy as np
import cv2
from tqdm import tqdm
import torch

from model_512 import Model
from utils import create_dir, seeding
from dataset import read_rows
from patch_sampling import CLASS_CONFIG
from prompts import CLASS_NAMES

PATCH = 512   # model input size
TILE_BATCH = 4


def predict_full_image(model, image_rgb, task_id, scale_id, device):
    tile = CLASS_CONFIG[int(task_id)]["crop"]
    H, W = image_rgb.shape[:2]

    # pad up to a whole number of tiles (white border)
    ph = (tile - H % tile) % tile
    pw = (tile - W % tile) % tile
    img = cv2.copyMakeBorder(image_rgb, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    Hp, Wp = img.shape[:2]
    pred = np.zeros((Hp, Wp), np.float32)

    task_t = torch.tensor([task_id], dtype=torch.long, device=device)
    scale_t = torch.tensor([scale_id], dtype=torch.long, device=device)

    # gather tile positions, run them in small batches
    coords = [(t, l) for t in range(0, Hp, tile) for l in range(0, Wp, tile)]
    for k in range(0, len(coords), TILE_BATCH):
        batch_coords = coords[k:k + TILE_BATCH]
        tiles = []
        for (t, l) in batch_coords:
            win = img[t:t + tile, l:l + tile]
            interp = cv2.INTER_AREA if tile > PATCH else cv2.INTER_LINEAR
            tiles.append(cv2.resize(win, (PATCH, PATCH), interpolation=interp))
        inp = np.stack(tiles).transpose(0, 3, 1, 2) / 255.0
        inp = torch.from_numpy(inp).float().to(device)
        b = inp.shape[0]

        with torch.no_grad():
            out = torch.sigmoid(model(inp, task_t.expand(b), scale_t.expand(b)))
        out = out[:, 0].cpu().numpy()

        for (t, l), o in zip(batch_coords, out):
            o = cv2.resize(o, (tile, tile), interpolation=cv2.INTER_LINEAR)
            pred[t:t + tile, l:l + tile] = o

    pred = pred[:H, :W]                              # remove padding
    return (pred > 0.5).astype(np.uint8) * 255


if __name__ == "__main__":
    seeding(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model().to(device)
    model.load_state_dict(torch.load("files/checkpoint.pth", map_location=device))
    model.eval()

    val_csv = "val_list.csv"
    # If the CSV's absolute paths don't resolve locally, set e.g.
    #   path_replace = ("/media/iml1/umair/reconstructed_HATs_data", "/your/local/root")
    path_replace = None
    rows = read_rows(val_csv)

    out_root = "predicted_images"
    for name in CLASS_NAMES:
        create_dir(f"{out_root}/{name}")

    for row in tqdm(rows, total=len(rows)):
        img_path = row["image_path"]
        if path_replace:
            img_path = img_path.replace(path_replace[0], path_replace[1])

        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])

        image_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            print(f"skip (unreadable): {img_path}")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        pred = predict_full_image(model, image_rgb, task_id, scale_id, device)

        name = row["name"].split(".")[0]
        cls = CLASS_NAMES[task_id]
        cv2.imwrite(f"{out_root}/{cls}/{name}.png", pred)

    print(f"Saved full-image predictions under {out_root}/<class>/")
