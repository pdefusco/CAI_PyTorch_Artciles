import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

RANDOM_SEED = 42
NUM_SAMPLES = 100_000
NUM_FEATURES = 20
BATCH_SIZE = 1024
NUM_EPOCHS = 20
LEARNING_RATE = 0.001


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------
# Device
# ---------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("PyTorch Feedforward Neural Network")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"Device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"GPU memory: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )

print("=" * 60)


# ---------------------------------------------------------
# Generate synthetic data
# ---------------------------------------------------------

print("\nGenerating dataset...")

X, y = make_classification(
    n_samples=NUM_SAMPLES,
    n_features=NUM_FEATURES,
    n_informative=15,
    n_redundant=5,
    n_classes=2,
    random_state=RANDOM_SEED,
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_SEED,
)


# Convert NumPy arrays to PyTorch tensors

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)


# ---------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

print(f"Training samples: {len(train_dataset):,}")
print(f"Test samples:     {len(test_dataset):,}")


# ---------------------------------------------------------
# Neural Network
# ---------------------------------------------------------

model = nn.Sequential(
    nn.Linear(NUM_FEATURES, 128),
    nn.ReLU(),

    nn.Linear(128, 64),
    nn.ReLU(),

    nn.Linear(64, 32),
    nn.ReLU(),

    nn.Linear(32, 1),
)

model = model.to(device)

print("\nModel:")
print(model)


# ---------------------------------------------------------
# Loss and optimizer
# ---------------------------------------------------------

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

print("\nStarting training...\n")

for epoch in range(NUM_EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in train_loader:

        # Move batch to GPU
        features = features.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(features)

        # Compute loss
        loss = criterion(logits, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item() * features.size(0)

        # Convert logits into binary predictions
        predictions = (torch.sigmoid(logits) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    print(
        f"Epoch [{epoch + 1:02d}/{NUM_EPOCHS}] "
        f"Loss: {epoch_loss:.4f} "
        f"Accuracy: {epoch_accuracy:.4f}"
    )


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

model.eval()

test_loss = 0.0
correct = 0
total = 0

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)

        loss = criterion(logits, labels)

        test_loss += loss.item() * features.size(0)

        predictions = (torch.sigmoid(logits) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)


test_loss /= total
test_accuracy = correct / total


print("\n" + "=" * 60)
print("Test Results")
print("=" * 60)
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print("=" * 60)


# ---------------------------------------------------------
# Save model
# ---------------------------------------------------------

model_path = "feedforward_model.pt"

torch.save(
    model.state_dict(),
    model_path,
)

print(f"\nModel saved to: {model_path}")
