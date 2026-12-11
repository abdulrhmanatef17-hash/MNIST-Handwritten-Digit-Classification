
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "Dataset"
SPLITS_DIR = DATASET_DIR / "Splits"

FEATURES_DIR = BASE_DIR / "Features" / "ResNet50"
RESULTS_DIR = BASE_DIR / "Results" / "Feature Extraction"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 128
FEATURE_SIZE = 2048
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 1 - RESNET50 FEATURE EXTRACTION")
print("=" * 70)

print("\nDevice:", DEVICE)
print("Batch Size:", BATCH_SIZE)
print("Image Size:", IMAGE_SIZE)
print("Features per Image:", FEATURE_SIZE)


# ==========================================================
# 1. IMAGE PREPROCESSING
# ==========================================================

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


# ==========================================================
# 2. CUSTOM DATASET
# ==========================================================

class MNISTFeatureDataset(Dataset):

    def __init__(self, dataset, indices, source):

        self.dataset = dataset
        self.indices = indices
        self.source = source

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, position):

        original_index = int(
            self.indices[position]
        )

        image, label = self.dataset[
            original_index
        ]

        image_id = (
            f"{self.source}-{original_index:05d}"
        )

        return image, label, image_id


# ==========================================================
# 3. LOAD DATASETS
# ==========================================================

print("\n1. LOADING DATASETS")
print("-" * 70)

original_train = MNIST(
    root=str(DATASET_DIR),
    train=True,
    download=False,
    transform=preprocessing
)

original_test = MNIST(
    root=str(DATASET_DIR),
    train=False,
    download=False,
    transform=preprocessing
)

train_indices = np.load(
    SPLITS_DIR / "Train Indices.npy"
)

validation_indices = np.load(
    SPLITS_DIR / "Validation Indices.npy"
)

test_indices = np.load(
    SPLITS_DIR / "Test Indices.npy"
)

train_dataset = MNISTFeatureDataset(
    original_train,
    train_indices,
    "Original Train"
)

validation_dataset = MNISTFeatureDataset(
    original_train,
    validation_indices,
    "Original Train"
)

test_dataset = MNISTFeatureDataset(
    original_test,
    test_indices,
    "Original Test"
)

print("Training Images:", len(train_dataset))
print("Validation Images:", len(validation_dataset))
print("Testing Images:", len(test_dataset))


# ==========================================================
# 4. CREATE DATA LOADERS
# ==========================================================

print("\n2. CREATING DATA LOADERS")
print("-" * 70)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training Batches:", len(train_loader))
print("Validation Batches:", len(validation_loader))
print("Testing Batches:", len(test_loader))


# ==========================================================
# 5. LOAD PRE-TRAINED RESNET50
# ==========================================================

print("\n3. LOADING PRE-TRAINED RESNET50")
print("-" * 70)

weights = ResNet50_Weights.IMAGENET1K_V2

model = resnet50(weights=weights)

original_parameters = sum(
    p.numel() for p in model.parameters()
)

# Remove original classification layer
model.fc = nn.Identity()

# Freeze all model parameters
for parameter in model.parameters():

    parameter.requires_grad = False

model = model.to(DEVICE)

# Disable training behavior
model.eval()

total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Model: ResNet50")
print("Weights: ImageNet V2")
print("Original Parameters:", original_parameters)
print("Feature Extractor Parameters:", total_parameters)
print("Trainable Parameters:", trainable_parameters)
print("Classification Layer: REMOVED")
print("Backbone: FROZEN")
print("Model Mode: EVALUATION")

assert trainable_parameters == 0
assert not model.training


# ==========================================================
# 6. VERIFY FEATURE EXTRACTION
# ==========================================================

print("\n4. FEATURE EXTRACTION TEST")
print("-" * 70)

sample_images, sample_labels, sample_ids = next(
    iter(train_loader)
)

sample_images = sample_images.to(DEVICE)

with torch.inference_mode():

    sample_features = model(sample_images)

print("Input Shape:", sample_images.shape)
print("Output Shape:", sample_features.shape)
print("Output Device:", sample_features.device)

assert sample_features.shape == (
    len(sample_images),
    FEATURE_SIZE
)

assert torch.isfinite(sample_features).all().item()

print("Feature Extraction Test: PASSED")

del sample_images
del sample_features


# ==========================================================
# 7. FEATURE EXTRACTION FUNCTION
# ==========================================================

def extract_features(loader, split_name):

    print(f"\nEXTRACTING {split_name.upper()} FEATURES")
    print("-" * 70)

    output_file = (
        FEATURES_DIR /
        f"{split_name} Features.csv"
    )

    temporary_file = (
        FEATURES_DIR /
        f"{split_name} Features.tmp"
    )

    metadata = pd.read_csv(
        SPLITS_DIR / f"{split_name} Metadata.csv"
    )

    feature_columns = [
        f"Feature {i + 1}"
        for i in range(FEATURE_SIZE)
    ]

    total_images = 0
    feature_minimum = float("inf")
    feature_maximum = float("-inf")

    start_time = time.perf_counter()

    with torch.inference_mode():

        for batch_index, (
            images,
            labels,
            image_ids
        ) in enumerate(
            tqdm(
                loader,
                desc=f"{split_name} Extraction",
                unit="batch"
            )
        ):

            images = images.to(DEVICE)

            features = model(images)

            features = features.cpu().numpy()

            labels = labels.numpy()

            batch_size = len(labels)

            assert features.shape == (
                batch_size,
                FEATURE_SIZE
            )

            assert np.isfinite(features).all()

            expected_metadata = metadata.iloc[
                total_images:
                total_images + batch_size
            ]

            assert list(image_ids) == (
                expected_metadata["Image ID"].tolist()
            )

            assert np.array_equal(
                labels,
                expected_metadata["Label"].to_numpy()
            )

            feature_minimum = min(
                feature_minimum,
                float(features.min())
            )

            feature_maximum = max(
                feature_maximum,
                float(features.max())
            )

            batch_df = pd.DataFrame(
                features,
                columns=feature_columns
            )

            batch_df.insert(
                0,
                "Image ID",
                list(image_ids)
            )

            batch_df["Label"] = labels

            batch_df.to_csv(
                temporary_file,
                mode="w" if batch_index == 0 else "a",
                header=(batch_index == 0),
                index=False,
                float_format="%.9g"
            )

            total_images += batch_size

    elapsed_time = time.perf_counter() - start_time

    assert total_images == len(loader.dataset)

    temporary_file.replace(output_file)

    file_size = (
        output_file.stat().st_size / (1024 ** 2)
    )

    print("\nExtraction Completed")
    print("Split:", split_name)
    print("Images:", total_images)
    print("Features per Image:", FEATURE_SIZE)
    print("Minimum Feature:", feature_minimum)
    print("Maximum Feature:", feature_maximum)
    print("Extraction Time:", round(elapsed_time, 2), "seconds")
    print("File Size:", round(file_size, 2), "MB")
    print("Output File:", output_file)

    return {
        "Split": split_name,
        "Images": total_images,
        "Features per Image": FEATURE_SIZE,
        "CSV Columns": FEATURE_SIZE + 2,
        "Minimum Feature": feature_minimum,
        "Maximum Feature": feature_maximum,
        "Extraction Time Seconds": elapsed_time,
        "File Size MB": file_size
    }


# ==========================================================
# 8. EXTRACT ALL DATASET FEATURES
# ==========================================================

print("\n5. EXTRACTING DATASET FEATURES")
print("=" * 70)

overall_start = time.perf_counter()

train_summary = extract_features(
    train_loader,
    "Train"
)

validation_summary = extract_features(
    validation_loader,
    "Validation"
)

test_summary = extract_features(
    test_loader,
    "Test"
)

overall_time = (
    time.perf_counter() - overall_start
)


# ==========================================================
# 9. SAVE EXTRACTION SUMMARY
# ==========================================================

summary_df = pd.DataFrame([
    train_summary,
    validation_summary,
    test_summary
])

summary_df.to_csv(
    RESULTS_DIR / "Extraction Summary.csv",
    index=False
)

print("\n6. FEATURE EXTRACTION SUMMARY")
print("=" * 70)

print(
    summary_df.round(4).to_string(index=False)
)

print("\nTotal Extracted Images:",
      summary_df["Images"].sum())

print("Total Extracted Features:",
      summary_df["Images"].sum() * FEATURE_SIZE)

print("Total Extraction Time:",
      round(overall_time, 2), "seconds")

print("Total CSV Size:",
      round(summary_df["File Size MB"].sum(), 2),
      "MB")

assert summary_df["Images"].sum() == 70000

print("\nFeatures Directory:", FEATURES_DIR)
print("Results Directory:", RESULTS_DIR)

print("\n" + "=" * 70)
print("RESNET50 FEATURE EXTRACTION: PASSED")
print("=" * 70)
