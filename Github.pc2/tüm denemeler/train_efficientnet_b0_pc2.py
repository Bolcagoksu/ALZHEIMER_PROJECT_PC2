import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from torch.utils.data import DataLoader

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# ==================================
# DEVICE
# ==================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("DEVICE:", device)

# ==================================
# PATHS
# ==================================

train_dir = r"C:\stack_3class_split\train"
val_dir   = r"C:\stack_3class_split\val"
test_dir  = r"C:\stack_3class_split\test"

# ==================================
# TRANSFORMS
# ==================================

train_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.5,0.5,0.5],
        [0.5,0.5,0.5]
    )
])

test_transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.5,0.5,0.5],
        [0.5,0.5,0.5]
    )
])

# ==================================
# DATASETS
# ==================================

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

# ==================================
# DATALOADERS
# ==================================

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

# ==================================
# MODEL
# ==================================

model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

num_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 3)
)

model = model.to(device)



# ==================================
# CLASS WEIGHTS
# ==================================

class_weights = torch.tensor(
    [2.52, 1.28, 1.00],
    dtype=torch.float
).to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

# ==================================
# OPTIMIZER
# ==================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

# ==================================
# SCHEDULER
# ==================================

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

# ==================================
# TRAIN SETTINGS
# ==================================

epochs = 25

patience = 6

best_acc = 0

best_model = copy.deepcopy(
    model.state_dict()
) 

early_counter = 0

# ==================================
# TRAIN LOOP
# ==================================

for epoch in range(epochs):

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            preds == labels
        ).sum().item()

    train_acc = (
        100 * correct / total
    )
        # ==========================
    # VALIDATION
    # ==========================

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, preds = torch.max(
                outputs,
                1
            )

            val_total += labels.size(0)

            val_correct += (
                preds == labels
            ).sum().item()

    val_acc = (
        100 * val_correct / val_total
    )

    scheduler.step(val_acc)

    print("\n====================")
    print(f"EPOCH {epoch+1}")

    print(
        "TRAIN ACC:",
        round(train_acc, 2)
    )

    print(
        "VAL ACC:",
        round(val_acc, 2)
    )

    # ==========================
    # BEST MODEL
    # ==========================

    if val_acc > best_acc:

        best_acc = val_acc

        best_model = copy.deepcopy(
            model.state_dict()
        )

        early_counter = 0

        print(
            "BEST MODEL UPDATED"
        )

    else:

        early_counter += 1

        print(
            "Early stop counter:",
            early_counter
        )

    # ==========================
    # EARLY STOPPING
    # ==========================

    if early_counter >= patience:

        print("\n🔥 EARLY STOPPING")

        break

# ==================================
# LOAD BEST MODEL
# ==================================

model.load_state_dict(
    best_model
)

# ==================================
# TEST
# ==================================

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

        _, preds = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            preds == labels
        ).sum().item()

        all_preds.extend(
            preds.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

test_acc = (
    100 * correct / total
)

print("\n🔥 FINAL TEST ACC:",
      test_acc)

print("\nCLASSIFICATION REPORT:\n")

print(
    classification_report(
        all_labels,
        all_preds,
        target_names=train_dataset.classes
    )
)

print("\nCONFUSION MATRIX:\n")

print(
    confusion_matrix(
        all_labels,
        all_preds
    )
)

# ==================================
# SAVE MODEL
# ==================================

torch.save(
    model.state_dict(),
    "efficientnet_b0_pc2_best.pth"
)