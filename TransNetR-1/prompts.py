"""Class prompts and id mappings for the CONCH-conditioned TransNetR.

Data: Omni-Seg / PrPSeg HATs renal pathology benchmark.
  task_id  -> tissue type   (magnification baked into the prompt text)
  scale_id -> magnification, Omni-Seg encoding: 0=5x, 1=10x, 2=20x, 3=40x

In this dataset class -> scale is 1:1 (see CLASS_SCALE); only scales {0,1,3} occur.
"""

NUM_CLASSES = 6
NUM_SCALES = 4   # 0..3 (5x, 10x, 20x, 40x); 20x (id 2) is unused but kept for direct indexing

# task_id -> short name
CLASS_NAMES = ["DT", "PT", "CAP", "TUFT", "VES", "PTC"]

# task_id -> optimal scale_id (Omni-Seg Fig. 2)
CLASS_SCALE = {0: 1, 1: 1, 2: 0, 3: 0, 4: 1, 5: 3}

# task_id -> CONCH prompt. Order MUST match task_id. Magnification baked in.
CLASS_PROMPTS = [
    "A 10x magnification histopathology image of distal tubules, medium-sized "
    "scattered tubular cross-sections lined by epithelial cells without a brush border.",
    "A 10x magnification histopathology image of proximal tubules, medium-sized "
    "scattered tubular structures with brush-border epithelium.",
    "A 5x magnification histopathology image of a glomerular capsule, a single large "
    "rounded glomerulus enclosed by Bowman's capsule.",
    "A 5x magnification histopathology image of a glomerular tuft, a single large "
    "lobulated capillary tuft inside the glomerulus.",
    "A 10x magnification histopathology image of arteries, medium-sized vessels "
    "with thick muscular walls and an open lumen.",
    "A 40x magnification histopathology image of peritubular capillaries, many "
    "tiny scattered thin-walled capillaries between the tubules.",
]

assert len(CLASS_PROMPTS) == NUM_CLASSES == len(CLASS_NAMES)
