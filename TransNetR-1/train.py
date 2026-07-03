
import os
import time
import datetime
import numpy as np
import albumentations as A
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils import seeding, create_dir, print_and_save, epoch_time, calculate_metrics
from model_512 import Model
from metrics import DiceBCELoss
from dataset import HATsDataset, PatchFolderDataset
from prompts import CLASS_NAMES


def worker_init_fn(worker_id):
    np.random.seed((torch.initial_seed() + worker_id) % (2**32))


def per_class_str(per_class):
    parts, means = [], []
    for tid in range(len(CLASS_NAMES)):
        dice_sum, count = per_class[tid]
        if count > 0:
            d = dice_sum / count
            means.append(d)
            parts.append(f"{CLASS_NAMES[tid]}:{d:.4f}")
        else:
            parts.append(f"{CLASS_NAMES[tid]}:n/a")
    mean = f"{np.mean(means):.4f}" if means else "n/a"
    return " ".join(parts) + f" | mean:{mean}"


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()

    epoch_loss = 0.0
    epoch_jac = epoch_f1 = epoch_recall = epoch_precision = 0.0
    per_class = {tid: [0.0, 0] for tid in range(len(CLASS_NAMES))}   # tid -> [dice_sum, count]

    for x, y, w, task_id, scale_id in loader:
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)
        w = w.to(device, dtype=torch.float32)
        task_id = task_id.to(device, dtype=torch.long)
        scale_id = scale_id.to(device, dtype=torch.long)

        with torch.set_grad_enabled(train):
            y_pred = model(x, task_id, scale_id)
            loss = loss_fn(y_pred, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epoch_loss += loss.item()

        batch_jac, batch_f1, batch_recall, batch_precision = [], [], [], []
        for j, (yt, yp) in enumerate(zip(y, y_pred)):
            score = calculate_metrics(yt, yp)
            batch_jac.append(score[0])
            batch_f1.append(score[1])
            batch_recall.append(score[2])
            batch_precision.append(score[3])
            tid = int(task_id[j])
            per_class[tid][0] += score[1]   # score[1] = Dice/F1
            per_class[tid][1] += 1

        epoch_jac += np.mean(batch_jac)
        epoch_f1 += np.mean(batch_f1)
        epoch_recall += np.mean(batch_recall)
        epoch_precision += np.mean(batch_precision)

    n = len(loader)
    return epoch_loss/n, [epoch_jac/n, epoch_f1/n, epoch_recall/n, epoch_precision/n], per_class


if __name__ == "__main__":
    """ Seeding """
    seeding(42)

    """ Directories """
    create_dir("files")

    """ Training logfile """
    train_log_path = "files/train_log.txt"
    if os.path.exists(train_log_path):
        print("Log file exists")
    else:
        with open(train_log_path, "w") as f:
            f.write("\n")

    """ Record Date & Time """
    print_and_save(train_log_path, str(datetime.datetime.now()))

    """ Hyperparameters """
    image_size = 512
    batch_size = 2
    num_epochs = 500
    lr = 1e-4
    early_stopping_patience = 50
    checkpoint_path = "files/checkpoint.pth"

    train_csv = "train_list.csv"
    valid_csv = "val_list.csv"
    # If running where the CSV's absolute paths don't resolve, set e.g.
    #   path_replace = ("/media/iml1/umair/reconstructed_HATs_data", "/your/local/root")
    path_replace = None

    data_str = f"Image Size: {image_size}\nBatch Size: {batch_size}\nLR: {lr}\nEpochs: {num_epochs}\n"
    data_str += f"Early Stopping Patience: {early_stopping_patience}\n"
    print_and_save(train_log_path, data_str)

    """ Data augmentation: Transforms """
    transform = A.Compose([
        A.Rotate(limit=35, p=0.3),
        A.HorizontalFlip(p=0.3),
        A.VerticalFlip(p=0.3),
        A.CoarseDropout(p=0.3, max_holes=10, max_height=32, max_width=32)
    ])

    """ Dataset and loader """
    train_dataset = HATsDataset(train_csv, patch_size=image_size, transform=transform, path_replace=path_replace)
    # Validation reads pre-extracted patches (run: python extract_val_patches.py first)
    valid_dataset = PatchFolderDataset("val_patches/index.csv", path_replace=path_replace, patch_size=image_size)

    data_str = f"Dataset Size:\nTrain: {len(train_dataset)} - Valid: {len(valid_dataset)}\n"
    print_and_save(train_log_path, data_str)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, worker_init_fn=worker_init_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=2, worker_init_fn=worker_init_fn)

    """ Model """
    device = torch.device('cuda')
    model = Model().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, verbose=True)
    loss_fn = DiceBCELoss()
    print_and_save(train_log_path, "Optimizer: Adam\nLoss: BCE Dice Loss\n")

    """ Training the model """
    best_valid_metrics = 0.0
    early_stopping_count = 0

    for epoch in range(num_epochs):
        start_time = time.time()

        train_loss, train_metrics, train_pc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        valid_loss, valid_metrics, valid_pc = run_epoch(model, valid_loader, loss_fn, device)
        scheduler.step(valid_loss)

        if valid_metrics[1] > best_valid_metrics:
            data_str = f"Valid F1 improved from {best_valid_metrics:2.4f} to {valid_metrics[1]:2.4f}. Saving checkpoint: {checkpoint_path}"
            print_and_save(train_log_path, data_str)
            best_valid_metrics = valid_metrics[1]
            torch.save(model.state_dict(), checkpoint_path)
            early_stopping_count = 0
        elif valid_metrics[1] < best_valid_metrics:
            early_stopping_count += 1

        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        data_str = f"Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s\n"
        data_str += f"\tTrain Loss: {train_loss:.4f} - Jaccard: {train_metrics[0]:.4f} - F1: {train_metrics[1]:.4f} - Recall: {train_metrics[2]:.4f} - Precision: {train_metrics[3]:.4f}\n"
        data_str += f"\t Val. Loss: {valid_loss:.4f} - Jaccard: {valid_metrics[0]:.4f} - F1: {valid_metrics[1]:.4f} - Recall: {valid_metrics[2]:.4f} - Precision: {valid_metrics[3]:.4f}\n"
        data_str += f"\tTrain Dice/class: {per_class_str(train_pc)}\n"
        data_str += f"\t Val. Dice/class: {per_class_str(valid_pc)}\n"
        print_and_save(train_log_path, data_str)

        if early_stopping_count == early_stopping_patience:
            print_and_save(train_log_path, f"Early stopping: no F1 improvement for {early_stopping_patience} epochs.\n")
            break
