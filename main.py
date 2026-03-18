import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from math import floor
from cnn_classifier import CNNClassifier, train, validate

# TODO:
# import databse

EPOCHS = 10
image_load_amount: int = 1000
TRAIN_TEST_PERCENT: int = 10  # value between 0 - 100 (%)

if __name__ == '__main__':
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5],
                            [0.5, 0.5, 0.5])  # what does this do???
    ])

    # train_dataset = datasets.ImageFolder(root='data/train', transform=transform)  # change paths later
    # val_dataset = datasets.ImageFolder(root='data/val', transform=transform)

    full_dataset = datasets.ImageFolder(root='data/train', transform=transform)
    indices = np.random.choice(len(full_dataset), image_load_amount, replace=False)
    subset_dataset = Subset(full_dataset, indices)

    test_indices = np.random.choice(len(subset_dataset), floor(len(subset_dataset) * 100 / TRAIN_TEST_PERCENT), replace=False)
    all_indices = set(range(len(full_dataset)))
    test_indices = set(test_indices)
    train_indices = list(all_indices - test_indices)

    train_dataset = Subset(full_dataset, train_indices)
    test_dataset = Subset(full_dataset, test_indices)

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