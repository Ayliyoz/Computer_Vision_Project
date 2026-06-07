import csv
import os
from dataholder import DataHolder
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import numpy as np
from math import floor
import re
from cnn_classifier import train, validate
from models import MODEL_NAMES, create_model, get_model_settings
from sklearn.model_selection import StratifiedKFold
from datetime import datetime
from collections import Counter

# --- Sterowanie treningiem (k-fold + epoki) ---
EPOCHS = 10
N_SPLITS = 3
LEARNING_RATE = 3e-4
# Scheduler (ReduceLROnPlateau)
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
USE_OVERSAMPLING = True
# Normalizacja ImageNet — wymagana dla pretrained backbone'ów.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RESULTS_CSV = "results.csv"

RESULT_CSV_FIELDNAMES = [
    "time",
    "model",
    "fold",
    "epochs",
    "final_train_loss",
    "final_val_loss",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "tp",
    "tn",
    "fp",
    "fn",
    "roc_auc",
    "pr_auc",
]


def _metrics_to_csv_row(model_name, fold, train_loss, val_loss, metrics):
    return {
        "time": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "model": model_name,
        "fold": fold,
        "epochs": EPOCHS,
        "final_train_loss": f"{train_loss:.4f}",
        "final_val_loss": f"{val_loss:.4f}",
        "accuracy": f"{metrics['accuracy']:.4f}",
        "balanced_accuracy": f"{metrics['balanced_accuracy']:.4f}",
        "precision": f"{metrics['precision']:.4f}",
        "recall": f"{metrics['recall']:.4f}",
        "specificity": f"{metrics['specificity']:.4f}",
        "f1": f"{metrics['f1']:.4f}",
        "tp": metrics["tp"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "roc_auc": "" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}",
        "pr_auc": "" if metrics["pr_auc"] is None else f"{metrics['pr_auc']:.4f}",
    }


def _append_result_row(row):
    write_header = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RESULT_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _format_metrics_lines(metrics):
    """Zwraca listę linii tekstu do zapisu / wypisu (metryki binarne)."""
    roc = metrics["roc_auc"]
    pr = metrics["pr_auc"]
    roc_s = f"{roc:.4f}" if roc is not None else "N/A"
    pr_s = f"{pr:.4f}" if pr is not None else "N/A"
    return [
        f"Val Accuracy: {metrics['accuracy']:.4f}",
        f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}",
        f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, "
        f"Specificity: {metrics['specificity']:.4f}, F1: {metrics['f1']:.4f}",
        f"Confusion TP={metrics['tp']} TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']}",
        f"ROC-AUC: {roc_s}",
        f"PR-AUC (avg precision): {pr_s}",
    ]


def _build_transforms(image_size, train=True):
    steps = [transforms.Resize((image_size, image_size))]
    if train:
        steps.extend([
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(degrees=4),
            transforms.RandomAffine(degrees=0, translate=(0.01, 0.01), scale=(0.98, 1.02)),
            transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.03, hue=0.01),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(steps)


def load_labels():
    labels = {}
    datapoints = os.listdir(os.path.join("archive", "fruits"))
    datapoints.sort()
    for datapoint in datapoints:
        datapoint = datapoint.replace(".png", "")
        metapath = os.path.join("archive", "meta", datapoint, "info.txt")
        if not os.path.exists(metapath):
            continue
        with open(metapath) as info:
            total_text = info.read()
            regex = r'\nDEFECTS\[2\]=([0-9]{1})\n'
            search = re.search(regex, total_text)
            if search is None:
                print("SOMETHING'S FUCKED")
                exit()
            label = search.group(1)
            # print(f"Datapoint: {datapoint} has label: {label}")
            labels[datapoint + ".png"] = label
    return labels



if __name__ == '__main__':
    labels = load_labels()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Punkt 4: logity + BCEWithLogitsLoss (stabilniej niż Sigmoid + BCELoss).
    criterion = nn.BCEWithLogitsLoss()

    X = list(labels.keys())
    y = list(labels.values())

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for model_name in MODEL_NAMES:
        settings = get_model_settings(model_name)
        image_size = settings["image_size"]
        batch_size = settings["batch_size"]
        print(
            f"\n=== Model: {model_name} | input {image_size}x{image_size} | batch {batch_size} ===",
            flush=True,
        )

        train_transform = _build_transforms(image_size, train=True)
        val_transform = _build_transforms(image_size, train=False)
        train_base_dataset = DataHolder(
            image_dir=os.path.join("archive", "fruits"),
            label_map=labels,
            transform=train_transform,
        )
        val_base_dataset = DataHolder(
            image_dir=os.path.join("archive", "fruits"),
            label_map=labels,
            transform=val_transform,
        )

        for fold, (train_idx, val_idx) in enumerate(skf.split(X=X, y=y)):
            print(f"Fold {fold} — ładowanie modelu...", flush=True)
            model = create_model(model_name).to(device)
            print(f"Fold {fold} — start treningu", flush=True)
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=SCHEDULER_FACTOR,
                patience=SCHEDULER_PATIENCE
            )

            train_dataset = Subset(train_base_dataset, train_idx)
            val_dataset = Subset(val_base_dataset, val_idx)

            # Oversampling klas rzadkich: wagi probek odwrotnie proporcjonalne do liczby probek w klasie.
            train_labels = [int(y[i]) for i in train_idx]
            class_counts = Counter(train_labels)
            sample_weights = [1.0 / class_counts[label] for label in train_labels]
            sample_weights = torch.DoubleTensor(sample_weights)
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )

            if USE_OVERSAMPLING:
                train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)
            else:
                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            eval_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

            for epoch in range(EPOCHS):
                train_loss = train(model, train_loader, criterion, optimizer, device=device)
                val_loss, metrics = validate(model, eval_loader, criterion, device=device)
                print(
                    f"  Epoch {epoch + 1}/{EPOCHS} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Acc: {metrics['accuracy']:.4f}, "
                    f"F1: {metrics['f1']:.4f}, "
                    f"BA: {metrics['balanced_accuracy']:.4f}",
                    flush=True,
                )
                scheduler.step(val_loss)

            print(f"  Fold {fold} — ostatnia epoka (pełne metryki):")
            for line in _format_metrics_lines(metrics):
                print(f"    {line}")

            _append_result_row(
                _metrics_to_csv_row(model_name, fold, train_loss, val_loss, metrics)
            )