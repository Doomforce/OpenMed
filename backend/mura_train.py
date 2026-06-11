import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from sklearn.metrics import accuracy_score
from tqdm import tqdm

from mura_dataset import MURADataset


# -------------------------
# Config
# -------------------------

ROOT_DIR = "/home/hw2553685/Desktop/OpenMed/MURA-v1.1"

TRAIN_CSV = f"{ROOT_DIR}/train_image_paths.csv"
VALID_CSV = f"{ROOT_DIR}/valid_image_paths.csv"

BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

# -------------------------
# Dataset
# -------------------------

train_dataset = MURADataset(
    root_dir=ROOT_DIR,
    image_paths_file=TRAIN_CSV
)

valid_dataset = MURADataset(
    root_dir=ROOT_DIR,
    image_paths_file=VALID_CSV
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------------
# Model
# -------------------------

model = models.densenet121(weights="DEFAULT")

model.classifier = nn.Linear(
    model.classifier.in_features,
    1
)

model = model.to(DEVICE)

# -------------------------
# Loss + Optimizer
# -------------------------

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# -------------------------
# Training Loop
# -------------------------

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    model.train()

    running_loss = 0

    for images, labels in tqdm(train_loader):

        images = images.to(DEVICE)

        labels = labels.unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    print("Training Loss:", avg_loss)

    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())

            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(
        all_labels,
        all_preds
    )

    print("Validation Accuracy:", accuracy)

# -------------------------
# Save Model
# -------------------------

torch.save(
    model.state_dict(),
    "mura_model.pth"
)

print("\nModel saved as mura_model.pth")