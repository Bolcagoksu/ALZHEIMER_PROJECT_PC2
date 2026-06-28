import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("DEVICE:", device)

# =========================
# PC2 PATHS
# =========================

train_dir = "C:/stack_3class_split/train"

val_dir = "C:/stack_3class_split/val"

test_dir = "C:/stack_3class_split/test"

# =========================
# AUGMENTATION
# =========================

train_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05,0.05),
        scale=(0.95,1.05)
    ),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5,0.5,0.5],
        std=[0.5,0.5,0.5]
    )
])

test_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5,0.5,0.5],
        std=[0.5,0.5,0.5]
    )
])

# =========================
# DATASETS
# =========================

train_dataset = datasets.ImageFolder(
    train_dir,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    val_dir,
    transform=test_transform
)

test_dataset = datasets.ImageFolder(
    test_dir,
    transform=test_transform
)

# =========================
# DATALOADERS
# =========================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False
)

# =========================
# MODEL
# =========================

model = models.resnet50(pretrained=True)

num_features = model.fc.in_features

# 3 CLASS
model.fc = nn.Linear(num_features, 3)

model = model.to(device)

# =========================
# WEIGHTED LOSS
# =========================

weights = torch.tensor([1.4, 1.0, 1.6]).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)

# =========================
# OPTIMIZER
# =========================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001,
    weight_decay=1e-4
)

# =========================
# SCHEDULER
# =========================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    patience=3,
    factor=0.5
)

# =========================
# TRAINING
# =========================

epochs = 30

best_val_loss = 999999

patience = 5

counter = 0

best_model = copy.deepcopy(model.state_dict())

for epoch in range(epochs):

    # =====================
    # TRAIN
    # =====================

    model.train()

    train_loss = 0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        _, predicted = torch.max(outputs,1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total

    # =====================
    # VALIDATION
    # =====================

    model.eval()

    val_loss = 0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs,1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total

    scheduler.step(val_loss)

    print("\n======================")

    print(f"EPOCH {epoch+1}")

    print("TRAIN ACC:", train_acc)

    print("VAL ACC:", val_acc)

    print("VAL LOSS:", val_loss)

    # =====================
    # EARLY STOPPING
    # =====================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_model = copy.deepcopy(model.state_dict())

        counter = 0

        print("🔥 BEST MODEL UPDATED")

    else:

        counter += 1

        print("Early stop counter:", counter)

    if counter >= patience:

        print("\n🔥 EARLY STOPPING")

        break

# =========================
# LOAD BEST MODEL
# =========================

model.load_state_dict(best_model)

# =========================
# TEST
# =========================

model.eval()

all_preds = []

all_labels = []

correct = 0

total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs,1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())

        all_labels.extend(labels.cpu().numpy())

test_acc = 100 * correct / total

print("\n🔥 FINAL TEST ACC:", test_acc)

print("\nCLASSIFICATION REPORT:\n")

print(classification_report(
    all_labels,
    all_preds,
    target_names=train_dataset.classes
))

print("\nCONFUSION MATRIX:\n")

print(confusion_matrix(
    all_labels,
    all_preds
))

# =========================
# SAVE MODEL
# =========================

torch.save(
    model.state_dict(),
    "FINAL_MODEL_PC2.pth"
)

print("\n🔥 FINAL MODEL SAVED")