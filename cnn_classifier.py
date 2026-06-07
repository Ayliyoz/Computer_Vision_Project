import numpy as np
import torch
import torch.nn as nn
from torch import no_grad, cuda
from torch import device as torchdevice
from sklearn.metrics import roc_auc_score, average_precision_score

class CNNClassifier(nn.Module):
    def __init__(self):
        super(CNNClassifier, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 400 -> 200

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 200 -> 100

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 100 -> 50
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*50*50, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),   # Binary logits output
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def train(model, loader, criterion, optimizer, device=None):
    model.train()
    running_loss = 0.0
    if device is None:
        device = torchdevice("cuda" if cuda.is_available() else "cpu")

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)


def _binary_metrics_from_arrays(y_true, y_prob, threshold=0.5):
    """y_true, y_prob: 1D numpy arrays, values 0/1 and probabilities in [0,1]."""
    y_true = y_true.astype(np.float64).ravel()
    y_prob = y_prob.astype(np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.float64)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    if len(np.unique(y_true)) >= 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            roc_auc = None
        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except ValueError:
            pr_auc = None

    return {
        "accuracy": float(accuracy),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def validate(model, loader, criterion, device=None):
    model.eval()
    running_loss = 0.0
    if device is None:
        device = torchdevice("cuda" if cuda.is_available() else "cpu")

    prob_chunks = []
    label_chunks = []

    with no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            probs = torch.sigmoid(outputs)
            prob_chunks.append(probs.detach().cpu().flatten())
            label_chunks.append(labels.detach().cpu().flatten())

    if not prob_chunks:
        metrics = _binary_metrics_from_arrays(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        return 0.0, metrics

    y_prob = torch.cat(prob_chunks, dim=0).numpy()
    y_true = torch.cat(label_chunks, dim=0).numpy()
    metrics = _binary_metrics_from_arrays(y_true, y_prob)

    n_batches = max(len(loader), 1)
    val_loss = running_loss / n_batches
    return val_loss, metrics