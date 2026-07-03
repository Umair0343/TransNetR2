"""HATs dataset: reads the tab-separated CSV, loads each 3000x3000 source
image+mask, and samples one patch on the fly (per-class strategy in
patch_sampling.py). Yields (image, mask, edge_weight, task_id, scale_id)."""
import csv
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from patch_sampling import sample_patch, edge_weight


def read_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class HATsDataset(Dataset):
    def __init__(self, csv_path, patch_size=256, transform=None, path_replace=None, deterministic=False):
        """path_replace=(old, new) rewrites the absolute paths in the CSV (the CSV
        stores the training-machine paths). Leave None to use them as-is.

        deterministic=True seeds the patch sampler per-index, so each image always
        yields the SAME patch every epoch (use for validation/reproducible eval)."""
        self.rows = read_rows(csv_path)
        self.patch_size = patch_size
        self.transform = transform
        self.path_replace = path_replace
        self.deterministic = deterministic

    def __len__(self):
        return len(self.rows)

    def _path(self, p):
        if self.path_replace:
            p = p.replace(self.path_replace[0], self.path_replace[1])
        return p

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = cv2.imread(self._path(row["image_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(self._path(row["label_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"could not read {row['image_path']} / {row['label_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])

        rng = np.random.RandomState(idx) if self.deterministic else None
        img_p, mask_p = sample_patch(img, mask, task_id, self.patch_size, rng=rng)

        if self.transform is not None:
            aug = self.transform(image=img_p, mask=mask_p)
            img_p, mask_p = aug["image"], aug["mask"]

        bmask = (mask_p >= 127).astype(np.float32)
        weight = edge_weight(bmask)                       # recomputed after augmentation

        img_t = torch.from_numpy(img_p.transpose(2, 0, 1).copy()).float() / 255.0
        mask_t = torch.from_numpy(bmask)[None]            # [1, H, W]
        weight_t = torch.from_numpy(weight)[None]         # [1, H, W]
        return img_t, mask_t, weight_t, task_id, scale_id


class PatchFolderDataset(Dataset):
    """Reads pre-extracted patches listed in an index CSV (fast, no sampling).
    Produced by extract_val_patches.py. Resizes each patch to `patch_size` (the
    model's input) on load. Same output signature as HATsDataset."""
    def __init__(self, index_csv, path_replace=None, patch_size=256):
        self.rows = read_rows(index_csv)
        self.path_replace = path_replace
        self.patch_size = patch_size

    def __len__(self):
        return len(self.rows)

    def _path(self, p):
        if self.path_replace:
            p = p.replace(self.path_replace[0], self.path_replace[1])
        return p

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = cv2.imread(self._path(row["image_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(self._path(row["label_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"could not read {row['image_path']} / {row['label_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img.shape[0] != self.patch_size or img.shape[1] != self.patch_size:
            img = cv2.resize(img, (self.patch_size, self.patch_size), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)

        bmask = (mask >= 127).astype(np.float32)
        weight = edge_weight(bmask)

        img_t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
        mask_t = torch.from_numpy(bmask)[None]
        weight_t = torch.from_numpy(weight)[None]
        return img_t, mask_t, weight_t, int(row["task_id"]), int(row["scale_id"])
