
from pathlib import Path
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd
from torchvision.datasets import MNIST

# Directories
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset"
RESULTS_DIR = BASE_DIR / "Results" / "Dataset Analysis"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("DATASET ANALYSIS")
print("=" * 70)

# Load Dataset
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

train_images = train_dataset.data.numpy()
train_labels = train_dataset.targets.numpy()

test_images = test_dataset.data.numpy()
test_labels = test_dataset.targets.numpy()

# 1. Dataset Overview
print("\n1. DATASET OVERVIEW")
print("-" * 70)

print("Training Images:", len(train_images))
print("Testing Images:", len(test_images))
print("Total Images:", len(train_images) + len(test_images))
print("Training Shape:", train_images.shape)
print("Testing Shape:", test_images.shape)
print("Image Size: 28 x 28")
print("Channels: 1 (Grayscale)")
print("Data Type:", train_images.dtype)
print("Number of Classes:", len(np.unique(train_labels)))
print("Classes:", np.unique(train_labels))

# 2. Class Distribution
print("\n2. CLASS DISTRIBUTION")
print("-" * 70)

distribution = pd.DataFrame({
    "Class": np.arange(10),
    "Training": np.bincount(train_labels, minlength=10),
    "Testing": np.bincount(test_labels, minlength=10)
})

distribution["Total"] = (
    distribution["Training"] + distribution["Testing"]
)

distribution["Percentage"] = (
    distribution["Total"] / distribution["Total"].sum() * 100
).round(2)

print(distribution.to_string(index=False))

distribution.to_csv(
    RESULTS_DIR / "Class Distribution.csv",
    index=False
)

# 3. Pixel Statistics
print("\n3. PIXEL STATISTICS")
print("-" * 70)

statistics = []

for name, images in [
    ("Training", train_images),
    ("Testing", test_images)
]:
    statistics.append({
        "Dataset": name,
        "Minimum": int(images.min()),
        "Maximum": int(images.max()),
        "Mean": float(images.mean()),
        "Standard Deviation": float(images.std()),
        "Normalized Mean": float(images.mean() / 255),
        "Normalized Std": float(images.std() / 255)
    })

statistics_df = pd.DataFrame(statistics)

print(statistics_df.round(6).to_string(index=False))

statistics_df.to_csv(
    RESULTS_DIR / "Pixel Statistics.csv",
    index=False
)

# 4. Empty Images Detection
print("\n4. EMPTY IMAGES DETECTION")
print("-" * 70)

train_empty = int(
    np.sum(np.all(train_images == 0, axis=(1, 2)))
)

test_empty = int(
    np.sum(np.all(test_images == 0, axis=(1, 2)))
)

print("Empty Training Images:", train_empty)
print("Empty Testing Images:", test_empty)
print("Total Empty Images:", train_empty + test_empty)

# 5. Duplicate Detection
print("\n5. EXACT DUPLICATE DETECTION")
print("-" * 70)


def calculate_hashes(images, labels):
    hash_records = defaultdict(list)

    for index, (image, label) in enumerate(
        zip(images, labels)
    ):
        image_hash = hashlib.sha256(
            image.tobytes()
        ).hexdigest()

        hash_records[image_hash].append({
            "Index": index,
            "Label": int(label)
        })

    return hash_records


train_hashes = calculate_hashes(
    train_images,
    train_labels
)

test_hashes = calculate_hashes(
    test_images,
    test_labels
)

train_duplicates = len(train_images) - len(train_hashes)
test_duplicates = len(test_images) - len(test_hashes)

all_hashes = set(train_hashes) | set(test_hashes)

total_duplicates = (
    len(train_images)
    + len(test_images)
    - len(all_hashes)
)

print("Unique Training Images:", len(train_hashes))
print("Unique Testing Images:", len(test_hashes))
print("Training Duplicate Images:", train_duplicates)
print("Testing Duplicate Images:", test_duplicates)
print("Total Unique Images:", len(all_hashes))
print("Total Exact Duplicates:", total_duplicates)

# 6. Conflicting Labels
print("\n6. CONFLICTING LABELS DETECTION")
print("-" * 70)

conflicts = []

for image_hash in all_hashes:

    records = (
        train_hashes.get(image_hash, [])
        + test_hashes.get(image_hash, [])
    )

    labels = sorted({
        record["Label"] for record in records
    })

    if len(labels) > 1:
        conflicts.append({
            "Image Hash": image_hash,
            "Labels": str(labels),
            "Occurrences": len(records)
        })

print("Conflicting Image Groups:", len(conflicts))

pd.DataFrame(
    conflicts,
    columns=["Image Hash", "Labels", "Occurrences"]
).to_csv(
    RESULTS_DIR / "Conflicting Labels.csv",
    index=False
)

# 7. Training and Testing Overlap
print("\n7. DATA OVERLAP ANALYSIS")
print("-" * 70)

overlap = set(train_hashes) & set(test_hashes)

overlap_records = []

for image_hash in sorted(overlap):
    overlap_records.append({
        "Image Hash": image_hash,
        "Training Occurrences": len(train_hashes[image_hash]),
        "Testing Occurrences": len(test_hashes[image_hash])
    })

overlap_test_images = sum(
    len(test_hashes[h]) for h in overlap
)

print("Shared Unique Images:", len(overlap))
print("Overlapping Testing Images:", overlap_test_images)

pd.DataFrame(
    overlap_records,
    columns=[
        "Image Hash",
        "Training Occurrences",
        "Testing Occurrences"
    ]
).to_csv(
    RESULTS_DIR / "Dataset Overlap.csv",
    index=False
)

# 8. Final Summary
print("\n8. DATASET ANALYSIS SUMMARY")
print("-" * 70)

summary = {
    "Training Images": len(train_images),
    "Testing Images": len(test_images),
    "Total Images": len(train_images) + len(test_images),
    "Number of Classes": 10,
    "Image Width": 28,
    "Image Height": 28,
    "Channels": 1,
    "Empty Images": train_empty + test_empty,
    "Unique Images": len(all_hashes),
    "Exact Duplicates": total_duplicates,
    "Conflicting Image Groups": len(conflicts),
    "Shared Unique Images": len(overlap),
    "Overlapping Testing Images": overlap_test_images
}

summary_df = pd.DataFrame(
    summary.items(),
    columns=["Metric", "Value"]
)

print(summary_df.to_string(index=False))

summary_df.to_csv(
    RESULTS_DIR / "Dataset Analysis Summary.csv",
    index=False
)

print("\nResults Directory:", RESULTS_DIR)

print("\n" + "=" * 70)
print("DATASET ANALYSIS: COMPLETED")
print("=" * 70)
