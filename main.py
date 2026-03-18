import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from math import floor
import re
from cnn_classifier import CNNClassifier, train, validate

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
    datapoints = os.listdir(os.path.join("dataset", "Meta"))
    datapoints.sort()
    for datapoint in datapoints:
        with open(os.path.join("dataset", "Meta", datapoint, "info.txt")) as info:
            total_text = info.read()
            regex = r'\nDEFECTS\[2\]=([0-9]{1})\n'
            search = re.search(regex, total_text)
            if search is None:
                print("SOMETHING'S FUCKED")
                exit()
            label = search.group(1)
            print(f"Datapoint: {datapoint} has label: {label}")



if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                            [0.5, 0.5, 0.5])  # what does this do???
    ])

    labels = load_labels()
    exit()

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNClassifier().to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)


    for epoch in range(EPOCHS):
        train_loss = train(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, val_loader, criterion)

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")