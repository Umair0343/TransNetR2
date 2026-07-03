
import os, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from operator import add
import numpy as np
import cv2
from tqdm import tqdm
import torch
from model_512 import Model
from utils import create_dir, seeding
from utils import calculate_metrics
from metrics import hd_dist
from dataset import read_rows
from patch_sampling import sample_patch
from prompts import CLASS_NAMES

def calculate_hd(y_true, y_pred):
    y_true = y_true[0][0].detach().cpu().numpy()
    y_pred = y_pred[0][0].detach().cpu().numpy()

    y_pred = y_pred > 0.5
    y_pred = y_pred.astype(np.uint8)

    y_true = y_true > 0.5
    y_true = y_true.astype(np.uint8)

    return hd_dist(y_true, y_pred)


def evaluate(model, save_path, rows, size, path_replace=None):
    metrics_score = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    per_class_dice = {tid: [0.0, 0] for tid in range(len(CLASS_NAMES))}   # tid -> [dice_sum, count]
    time_taken = []

    for i, row in tqdm(enumerate(rows), total=len(rows)):
        name = row["name"].split(".")[0]
        img_path, mask_path = row["image_path"], row["label_path"]
        if path_replace:
            img_path = img_path.replace(path_replace[0], path_replace[1])
            mask_path = mask_path.replace(path_replace[0], path_replace[1])
        task_id = int(row["task_id"])
        scale_id = int(row["scale_id"])

        """ Load full image + mask, then extract one patch (per-index seed = reproducible) """
        image_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        full_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        patch_rgb, patch_mask = sample_patch(image_rgb, full_mask, task_id,
                                             patch_size=size[0], rng=np.random.RandomState(i))

        """ Image tensor (RGB, as trained) """
        save_img = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)
        image = patch_rgb.transpose(2, 0, 1) / 255.0
        image = torch.from_numpy(image[np.newaxis]).float().to(device)

        """ Mask tensor """
        save_mask = np.expand_dims(patch_mask, axis=-1)
        save_mask = np.concatenate([save_mask, save_mask, save_mask], axis=2)
        mask = (patch_mask / 255.0)[np.newaxis, np.newaxis].astype(np.float32)
        mask = torch.from_numpy(mask).to(device)

        """ Conditioning ids """
        task_t = torch.tensor([task_id], dtype=torch.long, device=device)
        scale_t = torch.tensor([scale_id], dtype=torch.long, device=device)

        with torch.no_grad():
            """ FPS calculation """
            start_time = time.time()
            y_pred = model(image, task_t, scale_t)
            y_pred = torch.sigmoid(y_pred)
            end_time = time.time() - start_time
            time_taken.append(end_time)

            """ Evaluation metrics """
            score = calculate_metrics(mask, y_pred)
            hd = calculate_hd(mask, y_pred)
            score.append(hd)
            metrics_score = list(map(add, metrics_score, score))
            per_class_dice[task_id][0] += score[1]   # score[1] = Dice/F1
            per_class_dice[task_id][1] += 1

            """ Predicted Mask """
            y_pred = y_pred[0].cpu().numpy()
            y_pred = np.squeeze(y_pred, axis=0)
            y_pred = y_pred > 0.5
            y_pred = y_pred.astype(np.int32)
            y_pred = y_pred * 255
            y_pred = np.array(y_pred, dtype=np.uint8)
            y_pred = np.expand_dims(y_pred, axis=-1)
            y_pred = np.concatenate([y_pred, y_pred, y_pred], axis=2)

        """ Save the image - mask - pred """
        line = np.ones((size[0], 10, 3)) * 255
        cat_images = np.concatenate([save_img, line, save_mask, line, y_pred], axis=1)
        cv2.imwrite(f"{save_path}/joint/{name}.jpg", cat_images)
        cv2.imwrite(f"{save_path}/mask/{name}.jpg", y_pred)

    n = len(rows)
    jaccard = metrics_score[0]/n
    f1 = metrics_score[1]/n
    recall = metrics_score[2]/n
    precision = metrics_score[3]/n
    acc = metrics_score[4]/n
    f2 = metrics_score[5]/n
    hd = metrics_score[6]/n

    print(f"Jaccard: {jaccard:1.4f} - F1: {f1:1.4f} - Recall: {recall:1.4f} - Precision: {precision:1.4f} - Acc: {acc:1.4f} - F2: {f2:1.4f} - HD: {hd:2.4f}")

    print("\nPer-class Dice:")
    class_means = []
    for tid in range(len(CLASS_NAMES)):
        dice_sum, count = per_class_dice[tid]
        if count > 0:
            d = dice_sum / count
            class_means.append(d)
            print(f"  {CLASS_NAMES[tid]:4s}: {d:1.4f}  (n={count})")
        else:
            print(f"  {CLASS_NAMES[tid]:4s}:  n/a    (n=0)")
    if class_means:
        print(f"  {'Mean':4s}: {np.mean(class_means):1.4f}")

    mean_time_taken = np.mean(time_taken)
    mean_fps = 1/mean_time_taken
    print("Mean FPS: ", mean_fps)


if __name__ == "__main__":
    """ Seeding """
    seeding(42)

    """ Load the checkpoint """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model()
    model = model.to(device)
    checkpoint_path = "files/checkpoint.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    """ Test dataset """
    test_csv = "val_list.csv"
    # If the CSV's absolute paths don't resolve locally, set e.g.
    #   path_replace = ("/media/iml1/umair/reconstructed_HATs_data", "/your/local/root")
    path_replace = None
    rows = read_rows(test_csv)

    save_path = "results/HATs"
    for item in ["mask", "joint"]:
        create_dir(f"{save_path}/{item}")

    size = (512, 512)
    create_dir(save_path)
    evaluate(model, save_path, rows, size, path_replace=path_replace)
