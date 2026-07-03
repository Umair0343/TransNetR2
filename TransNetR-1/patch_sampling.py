"""On-the-fly per-class patch extraction from the 3000x3000 HATs source images.

Each call to `sample_patch` crops ONE patch from a full image+mask using a
class-specific mix of sampling modes, with a tissue check and best-found fallback.

Modes
  fg        : window centered on a random foreground pixel   (guaranteed positive)
  boundary  : window centered on a random mask-boundary pixel (teaches edges)
  random    : window anywhere that passes the tissue check    (negatives/background)
  full      : a whole connected structure's bbox, resized to the patch (CAP/TUFT)
  axis      : VES only - PCA principal axis -> longitudinal vs cross-section framing
"""
import numpy as np
import cv2

TISSUE_THRESH = 0.10    # patch must be >=10% tissue
WHITE_CUTOFF = 220      # a pixel is "tissue" if its max channel <= 220 (i.e. not near-white)

# task_id -> sampling config. `crop` is the native window size pulled before resize.
CLASS_CONFIG = {
    0: dict(name="DT",   mix=dict(fg=0.30, boundary=0.30, random=0.40),            crop=512, min_fg=0.010, max_fg=0.95, attempts=30),
    1: dict(name="PT",   mix=dict(random=0.70, fg=0.20, boundary=0.10),            crop=512, min_fg=0.005, max_fg=0.95, attempts=30),
    2: dict(name="CAP",  mix=dict(full=0.30, fg=0.15, boundary=0.25, random=0.30), crop=512, min_fg=0.010, max_fg=0.95, attempts=30),
    3: dict(name="TUFT", mix=dict(full=0.30, fg=0.10, boundary=0.30, random=0.30), crop=512, min_fg=0.010, max_fg=0.95, attempts=30),
    4: dict(name="VES",  mix=dict(fg=0.30, axis=0.30, random=0.40),                crop=512, min_fg=0.010, max_fg=0.95, attempts=30),
    5: dict(name="PTC",  mix=dict(fg=0.40, boundary=0.20, random=0.40),            crop=512, min_fg=0.001, max_fg=0.95, attempts=50),
}

POSITIVE_MODES = {"fg", "boundary", "full", "axis"}


def _tissue_fraction(img):
    return float((img.max(axis=2) <= WHITE_CUTOFF).mean())


def _fg_fraction(mask):
    return float((mask >= 127).mean())


def _binary(mask):
    return (mask >= 127).astype(np.uint8)


def _pad_to(img, mask, size):
    h, w = mask.shape[:2]
    ph, pw = max(size - h, 0), max(size - w, 0)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    return img, mask


def _window(img, mask, top, left, size):
    """Crop a `size` window, clamping top/left so it stays inside the image."""
    h, w = mask.shape[:2]
    top = int(np.clip(top, 0, max(h - size, 0)))
    left = int(np.clip(left, 0, max(w - size, 0)))
    return img[top:top + size, left:left + size], mask[top:top + size, left:left + size]


def _boundary_pixels(bmask):
    k = np.ones((3, 3), np.uint8)
    grad = cv2.morphologyEx(bmask, cv2.MORPH_GRADIENT, k)
    return np.argwhere(grad > 0)   # (y, x)


def _full_structure(img, mask, bmask, rng):
    n, lbl = cv2.connectedComponents(bmask)
    if n <= 1:
        return None, None
    comp = rng.randint(1, n)                       # a random component, 1..n-1
    ys, xs = np.where(lbl == comp)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    half = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.6) + 1   # ~20% margin
    size = min(2 * half, min(mask.shape[:2]))
    return _window(img, mask, cy - size // 2, cx - size // 2, size)


def _axis_crop(img, mask, fg, crop, rng):
    if len(fg) < 2:
        y, x = fg[rng.randint(len(fg))]
        return _window(img, mask, y - crop // 2, x - crop // 2, crop)
    coords = fg.astype(np.float32)
    cov = np.cov((coords - coords.mean(0)).T)
    _, evecs = np.linalg.eigh(cov)
    axis, perp = evecs[:, -1], evecs[:, 0]         # principal vs perpendicular (y, x)
    y, x = fg[rng.randint(len(fg))]
    direction = axis if rng.rand() < 0.5 else perp  # longitudinal vs cross-section framing
    off = (rng.rand() - 0.5) * crop * 0.5
    cy, cx = y + direction[0] * off, x + direction[1] * off
    return _window(img, mask, cy - crop // 2, cx - crop // 2, crop)


def _make_crop(img, mask, bmask, fg, bd, mode, crop, rng):
    h, w = mask.shape[:2]
    if mode in ("fg", "boundary", "axis") and len(fg) == 0:
        mode = "random"
    if mode == "random":
        top = rng.randint(0, max(h - crop, 0) + 1)
        left = rng.randint(0, max(w - crop, 0) + 1)
        return _window(img, mask, top, left, crop)
    if mode == "fg":
        y, x = fg[rng.randint(len(fg))]
        return _window(img, mask, y - crop // 2, x - crop // 2, crop)
    if mode == "boundary":
        pts = bd if len(bd) else fg
        y, x = pts[rng.randint(len(pts))]
        return _window(img, mask, y - crop // 2, x - crop // 2, crop)
    if mode == "axis":
        return _axis_crop(img, mask, fg, crop, rng)
    if mode == "full":
        return _full_structure(img, mask, bmask, rng)
    return None, None


def edge_weight(bmask, boundary_w=2.0, band=3):
    """1.0 everywhere, `boundary_w` on a `band`-wide ring around the mask boundary."""
    k = np.ones((band, band), np.uint8)
    grad = cv2.morphologyEx(bmask.astype(np.uint8), cv2.MORPH_GRADIENT, k)
    w = np.ones(bmask.shape, np.float32)
    w[grad > 0] = boundary_w
    return w


def _resize(img, mask, patch_size):
    if img.shape[0] != patch_size or img.shape[1] != patch_size:
        interp = cv2.INTER_AREA if img.shape[0] > patch_size else cv2.INTER_LINEAR
        img = cv2.resize(img, (patch_size, patch_size), interpolation=interp)
        mask = cv2.resize(mask, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
    return img, mask


def sample_patch(img, mask, task_id, patch_size=256, rng=None):
    """Return (img_patch[HWC uint8 RGB], mask_patch[HW uint8 0/255]) at patch_size."""
    if rng is None:
        rng = np.random
    cfg = CLASS_CONFIG[int(task_id)]
    crop = cfg["crop"]

    img, mask = _pad_to(img, mask, crop)
    bmask = _binary(mask)
    fg = np.argwhere(bmask > 0)
    bd = _boundary_pixels(bmask)

    modes = list(cfg["mix"].keys())
    probs = np.array([cfg["mix"][m] for m in modes], dtype=float)
    probs /= probs.sum()

    best = None   # (tissue, img, mask) fallback if nothing passes
    for _ in range(cfg["attempts"]):
        mode = str(rng.choice(modes, p=probs))
        ip, mp = _make_crop(img, mask, bmask, fg, bd, mode, crop, rng)
        if ip is None or ip.size == 0:
            continue
        tissue = _tissue_fraction(ip)
        if best is None or tissue > best[0]:
            best = (tissue, ip, mp)
        ok_fg = True
        if mode in POSITIVE_MODES:
            ffg = _fg_fraction(mp)
            ok_fg = cfg["min_fg"] <= ffg <= cfg["max_fg"]
        if tissue >= TISSUE_THRESH and ok_fg:
            return _resize(ip, mp, patch_size)

    return _resize(best[1], best[2], patch_size)
