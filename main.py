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
from cnn_classifier import CNNClassifier, train, validate
from sklearn.model_selection import StratifiedKFold
from datetime import datetime
from collections import Counter

# --- Sterowanie treningiem (k-fold + epoki) ---
# Liczba epok na jeden fold (wewnątrz pętli `for epoch in range(EPOCHS):` poniżej).
EPOCHS = 10
# Liczba podziałów w walidacji krzyżowej StratifiedKFold.
N_SPLITS = 10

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
    train_transform = transforms.Compose([
        transforms.Resize((400, 400)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                            [0.5, 0.5, 0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((400, 400)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                            [0.5, 0.5, 0.5])
    ])

    labels = load_labels()
    train_base_dataset = DataHolder(image_dir=os.path.join("archive", "fruits"),
                                    label_map=labels,
                                    transform=train_transform)
    val_base_dataset = DataHolder(image_dir=os.path.join("archive", "fruits"),
                                  label_map=labels,
                                  transform=val_transform)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = "cpu"

    criterion = nn.BCELoss()

    X = list(labels.keys())
    y = list(labels.values())

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(X=X, y=y)):
        # Każdy fold od świeżego modelu i optymalizatora (właściwy k-fold).
        model = CNNClassifier().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        print(f"Fold {fold}")
        # print(f"Train indexes: {train_idx}")
        # print(f"Test indexes: {val_idx}")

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

        train_loader = DataLoader(train_dataset, batch_size=32, sampler=train_sampler)
        eval_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        for epoch in range(EPOCHS):
            train_loss = train(model, train_loader, criterion, optimizer)
            val_loss, val_acc = validate(model, eval_loader, criterion)
            print(
                f"  Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}"
            )

        with open("results.txt", "a") as output:
            output.write(f"Time: {datetime.now()}\n")
            output.write(f"Fold: {fold}\n")
            output.write(f"Epochs: {EPOCHS}\n")
            output.write(f"Final Train Loss: {train_loss:.4f}\n")
            output.write(f"Final Val Loss: {val_loss:.4f}, Final Val Accuracy: {val_acc:.4f}\n")