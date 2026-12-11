
from pathlib import Path
from torchvision.datasets import MNIST

# Project Directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset Directory
DATASET_DIR = BASE_DIR / "Dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("MNIST CLASSIFICATION AI")
print("DATASET DOWNLOAD")
print("=" * 65)

print("\nDataset Directory:", DATASET_DIR)

# Download Training Dataset
print("\nDownloading Training Dataset...")

train_dataset = MNIST(
    root=str(DATASET_DIR),
    train=True,
    download=True
)

# Download Testing Dataset
print("\nDownloading Testing Dataset...")

test_dataset = MNIST(
    root=str(DATASET_DIR),
    train=False,
    download=True
)

# Dataset Information
print("\nDATASET INFORMATION")
print("-" * 65)

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))
print("Total Images:", len(train_dataset) + len(test_dataset))

print("Training Data Shape:", train_dataset.data.shape)
print("Testing Data Shape:", test_dataset.data.shape)

print("Number of Classes:", len(train_dataset.classes))
print("Image Size:", train_dataset[0][0].size)
print("Image Mode:", train_dataset[0][0].mode)

# Dataset Verification
print("\nDATASET VERIFICATION")
print("-" * 65)

assert len(train_dataset) == 60000
assert len(test_dataset) == 10000

assert train_dataset.data.shape == (60000, 28, 28)
assert test_dataset.data.shape == (10000, 28, 28)

assert len(train_dataset.classes) == 10

print("Training Dataset: PASSED")
print("Testing Dataset: PASSED")
print("Image Dimensions: PASSED")
print("Number of Classes: PASSED")

print("\n" + "=" * 65)
print("DATASET DOWNLOAD AND VERIFICATION: PASSED")
print("=" * 65)
