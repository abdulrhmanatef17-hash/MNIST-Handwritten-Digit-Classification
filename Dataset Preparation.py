
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torchvision.datasets import MNIST
from torchvision import transforms
from sklearn.model_selection import train_test_split

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
SPLITS_DIR = DATASET_DIR / "Splits"
RESULTS_DIR = BASE_DIR / "Results" / "Dataset Preparation"

SPLITS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 64

np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("DATASET PREPARATION")
print("=" * 70)

# 1. Load Original Dataset
print("\n1. LOADING ORIGINAL DATASET")
print("-" * 70)

train_dataset = MNIST(
    root=str(DATASET_DIR),
    train=True,
    download=False
)

test_dataset = MNIST(
    root=str(DATASET_DIR),
    train=False,
    download=False
)

train_labels = train_dataset.targets.numpy()
test_labels = test_dataset.targets.numpy()

print("Original Training Images:", len(train_dataset))
print("Original Testing Images:", len(test_dataset))

# 2. Stratified Splitting
print("\n2. STRATIFIED DATASET SPLITTING")
print("-" * 70)

all_indices = np.arange(len(train_dataset))

train_indices, validation_indices = train_test_split(
    all_indices,
    train_size=50000,
    test_size=10000,
    stratify=train_labels,
    random_state=SEED,
    shuffle=True
)

test_indices = np.arange(len(test_dataset))

print("Training Images:", len(train_indices))
print("Validation Images:", len(validation_indices))
print("Testing Images:", len(test_indices))

# 3. Save Dataset Indices
print("\n3. SAVING DATASET SPLITS")
print("-" * 70)

np.save(
    SPLITS_DIR / "Train Indices.npy",
    train_indices
)

np.save(
    SPLITS_DIR / "Validation Indices.npy",
    validation_indices
)

np.save(
    SPLITS_DIR / "Test Indices.npy",
    test_indices
)

print("Train Indices: SAVED")
print("Validation Indices: SAVED")
print("Test Indices: SAVED")

# 4. Create Split Metadata
print("\n4. SAVING SPLIT METADATA")
print("-" * 70)


def save_metadata(indices, labels, source, split):

    metadata = pd.DataFrame({
        "Image ID": [
            f"{source}-{i:05d}" for i in indices
        ],
        "Original Index": indices,
        "Label": labels[indices],
        "Source": source,
        "Split": split
    })

    metadata.to_csv(
        SPLITS_DIR / f"{split} Metadata.csv",
        index=False
    )

    return metadata


train_metadata = save_metadata(
    train_indices,
    train_labels,
    "Original Train",
    "Train"
)

validation_metadata = save_metadata(
    validation_indices,
    train_labels,
    "Original Train",
    "Validation"
)

test_metadata = save_metadata(
    test_indices,
    test_labels,
    "Original Test",
    "Test"
)

print("Training Metadata: SAVED")
print("Validation Metadata: SAVED")
print("Testing Metadata: SAVED")

# 5. Class Distribution
print("\n5. CLASS DISTRIBUTION")
print("-" * 70)

distribution = pd.DataFrame({
    "Class": np.arange(10),

    "Training": np.bincount(
        train_labels[train_indices],
        minlength=10
    ),

    "Validation": np.bincount(
        train_labels[validation_indices],
        minlength=10
    ),

    "Testing": np.bincount(
        test_labels[test_indices],
        minlength=10
    )
})

distribution["Total"] = (
    distribution["Training"]
    + distribution["Validation"]
    + distribution["Testing"]
)

print(distribution.to_string(index=False))

distribution.to_csv(
    RESULTS_DIR / "Split Class Distribution.csv",
    index=False
)

# 6. Image Preprocessing
print("\n6. IMAGE PREPROCESSING")
print("-" * 70)

preprocessing = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

original_image, label = train_dataset[
    int(train_indices[0])
]

processed_image = preprocessing(original_image)

print("Original Image Size:", original_image.size)
print("Original Image Mode:", original_image.mode)

print("Processed Image Shape:", processed_image.shape)
print("Processed Image Type:", processed_image.dtype)

print("Minimum Value:", processed_image.min().item())
print("Maximum Value:", processed_image.max().item())
print("Sample Label:", label)

# 7. Split Verification
print("\n7. DATASET SPLIT VERIFICATION")
print("-" * 70)

train_set = set(train_indices.tolist())
validation_set = set(validation_indices.tolist())

train_validation_overlap = (
    train_set & validation_set
)

print(
    "Training and Validation Overlap:",
    len(train_validation_overlap)
)

assert len(train_indices) == 50000
assert len(validation_indices) == 10000
assert len(test_indices) == 10000

assert len(train_set) == 50000
assert len(validation_set) == 10000

assert len(train_validation_overlap) == 0

assert train_set | validation_set == set(
    range(len(train_dataset))
)

assert np.array_equal(
    test_indices,
    np.arange(len(test_dataset))
)

assert processed_image.shape == (
    3, IMAGE_SIZE, IMAGE_SIZE
)

assert processed_image.dtype == torch.float32

assert torch.isfinite(processed_image).all()

all_metadata = pd.concat([
    train_metadata,
    validation_metadata,
    test_metadata
], ignore_index=True)

assert all_metadata["Image ID"].is_unique

assert len(all_metadata) == 70000

print("Training Split: PASSED")
print("Validation Split: PASSED")
print("Testing Split: PASSED")
print("Unique Image IDs: PASSED")
print("Image Preprocessing: PASSED")
print("Split Integrity: PASSED")

# 8. Save Preparation Summary
summary = pd.DataFrame({
    "Parameter": [
        "Training Images",
        "Validation Images",
        "Testing Images",
        "Total Images",
        "Number of Classes",
        "Original Image Size",
        "Processed Image Size",
        "Processed Channels",
        "Random Seed",
        "Train Validation Overlap"
    ],

    "Value": [
        len(train_indices),
        len(validation_indices),
        len(test_indices),
        len(all_metadata),
        10,
        "28 x 28",
        "64 x 64",
        3,
        SEED,
        len(train_validation_overlap)
    ]
})

summary.to_csv(
    RESULTS_DIR / "Preparation Summary.csv",
    index=False
)

print("\nSplits Directory:", SPLITS_DIR)
print("Results Directory:", RESULTS_DIR)

print("\n" + "=" * 70)
print("DATASET PREPARATION: PASSED")
print("=" * 70)
