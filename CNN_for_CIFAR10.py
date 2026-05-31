"""
CIFAR-10 Image Classifier — CNN built from scratch with PyTorch.

Architecture: 3 convolutional blocks (3->32->64->128 filters) + 2 FC layers.
Optimizer   : Adam  |  Loss: CrossEntropyLoss  |  Epochs: 10
Result      : 74.41% test accuracy, no pretrained weights.

Usage:
    python CNN_for_CIFAR10.py

The CIFAR-10 dataset (~170 MB) is downloaded automatically on the first run.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import pandas as pd


# ── 1. Data Loading & Preprocessing ──────────────────────────────────────────
# Normalise each channel to [-1, 1] using mean=0.5, std=0.5.

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = CIFAR10(root="./data", train=True,  download=True, transform=transform)
testset  = CIFAR10(root="./data", train=False, download=True, transform=transform)

trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
testloader  = DataLoader(testset,  batch_size=64, shuffle=False)

print(f"Training samples : {len(trainset):,}")
print(f"Test samples     : {len(testset):,}")


# ── 2. CNN Architecture ───────────────────────────────────────────────────────
#
# Input : (B, 3, 32, 32)
# Conv1 + ReLU + MaxPool -> (B, 32, 16, 16)
# Conv2 + ReLU + MaxPool -> (B, 64,  8,  8)
# Conv3 + ReLU + MaxPool -> (B, 128, 4,  4)
# Flatten               -> (B, 2048)
# FC1  + ReLU           -> (B, 256)
# FC2                   -> (B, 10)   <- class logits

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3,   32,  kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # -> 32 x 16 x 16

            nn.Conv2d(32,  64,  kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # -> 64 x 8 x 8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # -> 128 x 4 x 4
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)   # flatten: (B, 128*4*4)
        x = self.fc_layers(x)
        return x


model     = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

print("\nModel architecture:")
print(model)


# ── 3. Training Loop ──────────────────────────────────────────────────────────
# Each epoch:
#   - Forward pass, compute loss, backward pass, update weights.
#   - Compute validation loss on the test set (no gradient).
#   - Save weights whenever validation loss improves.

train_losses  = []
val_losses    = []
best_val_loss = float("inf")
epochs        = 10

print("\nStarting training...\n")

for epoch in range(epochs):

    # ── Training phase ────────────────────────────────────────────────────────
    model.train()
    running_train_loss = 0.0

    for images, labels in trainloader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item()

    avg_train_loss = running_train_loss / len(trainloader)
    train_losses.append(avg_train_loss)

    # ── Validation phase ──────────────────────────────────────────────────────
    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():
        for xb, yb in testloader:
            preds = model(xb)
            running_val_loss += criterion(preds, yb).item()

    avg_val_loss = running_val_loss / len(testloader)
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch + 1:2d}/{epochs}  "
          f"train_loss={avg_train_loss:.4f}  "
          f"val_loss={avg_val_loss:.4f}")

    # ── Save best model ───────────────────────────────────────────────────────
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "best_model.pt")
        print(f"           => best_model.pt saved (val_loss={avg_val_loss:.4f})")


# ── 4. Loss Curves ────────────────────────────────────────────────────────────
loss_df = pd.DataFrame({
    "Training Loss":   train_losses,
    "Validation Loss": val_losses
})

plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs + 1), loss_df["Training Loss"],
         label="Training Loss",   marker='o')
plt.plot(range(1, epochs + 1), loss_df["Validation Loss"],
         label="Validation Loss", marker='s')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss (CIFAR-10)")
plt.legend()
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=150)
plt.show()
print("\nLoss curves saved to loss_curves.png")


# ── 5. Evaluation ─────────────────────────────────────────────────────────────
correct = 0
total   = 0

model.eval()
with torch.no_grad():
    for images, labels in testloader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total   += labels.size(0)

print(f"\nTest Accuracy: {correct / total * 100:.2f}%")
