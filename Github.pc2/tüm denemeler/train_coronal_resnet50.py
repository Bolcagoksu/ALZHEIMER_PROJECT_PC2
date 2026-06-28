import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

# =========================
# DEVICE
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("DEVICE:", device)

# =========================
# PC2 PATHS
# =========================

train_dir = "C:/coronal_split/train"

val_dir = "C:/coronal_split/val"

test_dir = "C:/coronal_split/test"

# =========================
# TRANSFORMS
# =========================

transform = transforms.Compose([

    transforms.Grayscale(num_output_channels=3),

    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# =========================
# DATASETS
# =========================

train_dataset = datasets.ImageFolder(
    train_dir,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    val_dir,
    transform=transform
)

test_dataset = datasets.ImageFolder(
    test_dir,
    transform=transform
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

# AD / CN
model.fc = nn.Linear(num_features, 2)

model = model.to(device)

# =========================
# LOSS
# =========================

criterion = nn.CrossEntropyLoss()

# =========================
# OPTIMIZER
# =========================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)

# =========================
# TRAINING
# =========================

epochs = 15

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

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total

    print("\n====================")

    print(f"EPOCH {epoch+1}")

    print("LOSS:", running_loss)

    print("TRAIN ACC:", train_acc)

# =========================
# TEST
# =========================

model.eval()

all_preds = []

all_labels = []

with torch.no_grad():

    correct = 0

    total = 0

    for images, labels in test_loader:

        images = images.to(device)

        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())

        all_labels.extend(labels.cpu().numpy())

test_acc = 100 * correct / total

print("\n🔥 TEST ACCURACY:", test_acc)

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
    "coronal_resnet50_pc2.pth"
)

print("\n🔥 PC2 RESNET50 MODEL KAYDEDILDI")