import os
from dataholder import DataHolder
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from math import floor
import re
from cnn_classifier import CNNClassifier, train, validate
from sklearn.model_selection import StratifiedKFold

# TODO:
# import database
# one datapoint is X images
# load every 10th image of datapoint
# make a mosaic of every 10th image
# training and eval: stratified kfold

EPOCHS = 10
image_load_amount: int = 1000
TRAIN_TEST_PERCENT: int = 10  # value between 0 - 100 (%)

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
    transform = transforms.Compose([
        transforms.Resize((400, 400)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                            [0.5, 0.5, 0.5])  # what does this do???
    ])

    labels = load_labels()
    dataset = DataHolder(image_dir=os.path.join("archive", "fruits"),
                         label_map=labels,
                         transform=transform)
    # data_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNClassifier().to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    X = list(labels.keys())
    y = list(labels.values())
    # image_paths = os.listdir(os.path.join("archive", "fruits"))  # must match dataset order
    # image_paths.sort()
    # y = [labels[os.path.basename(path)] for path in image_paths]

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X=X, y=y)):
        print(f"Fold {fold}")
        print(f"Train indexes: {train_idx}")
        print(f"Test indexes: {val_idx}")

        train_dataset = Subset(dataset, train_idx)
        val_dataset = Subset(dataset, val_idx)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        eval_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # for epoch in range(EPOCHS):
        train_loss = train(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, eval_loader, criterion)

    #     print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")