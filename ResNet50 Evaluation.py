import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    log_loss
)
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "Dataset"
SPLITS_DIR = DATASET_DIR / "Splits"

MODEL_PATH = (
    BASE_DIR
    / "Models"
    / "Approach 2"
    / "ResNet50"
    / "Best ResNet50.pth"
)

RESULTS_DIR = (
    BASE_DIR / "Results" / "ResNet50 Evaluation"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 64
BATCH_SIZE = 128
NUM_CLASSES = 10
DROPOUT = 0.3

CLASSES = list(range(NUM_CLASSES))

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 2 - RESNET50 EVALUATION")
print("=" * 70)

print("\n1. EVALUATION CONFIGURATION")
print("-" * 70)

print("Device:", DEVICE)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Number of Classes:", NUM_CLASSES)
print("Model Path:", MODEL_PATH)
print("Results Directory:", RESULTS_DIR)

assert MODEL_PATH.exists(), "Model file not found."


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

print("\n2. IMAGE PREPROCESSING")
print("-" * 70)

test_transform = transforms.Compose([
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

print("Data Augmentation: DISABLED")
print("ImageNet Normalization: ENABLED")


# ============================================================
# 3. LOAD TEST DATASET
# ============================================================

print("\n3. LOADING TEST DATASET")
print("-" * 70)

original_test_dataset = datasets.MNIST(
    root=str(DATASET_DIR),
    train=False,
    download=False,
    transform=test_transform
)

test_indices = np.load(
    SPLITS_DIR / "Test Indices.npy"
)

test_dataset = Subset(
    original_test_dataset,
    test_indices.tolist()
)

assert len(test_dataset) == 10000

assert len(np.unique(test_indices)) == 10000

assert np.array_equal(
    np.sort(test_indices),
    np.arange(len(original_test_dataset))
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Original Test Images:", len(original_test_dataset))
print("Selected Test Images:", len(test_dataset))
print("Test Batches:", len(test_loader))
print("Test Dataset Verification: PASSED")


# ============================================================
# 4. REBUILD RESNET50
# ============================================================

print("\n4. LOADING BEST RESNET50 MODEL")
print("-" * 70)

model = models.resnet50(weights=None)

in_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(p=DROPOUT),
    nn.Linear(in_features, NUM_CLASSES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

# Support common checkpoint formats.

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]

elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]

else:
    state_dict = checkpoint

model.load_state_dict(
    state_dict,
    strict=True
)

model = model.to(DEVICE)
model.eval()

total_parameters = sum(
    p.numel() for p in model.parameters()
)

model_size = (
    MODEL_PATH.stat().st_size / (1024 ** 2)
)

print("Model: ResNet50")
print("Checkpoint: Best ResNet50")
print("Total Parameters:", total_parameters)
print(f"Model Size: {model_size:.2f} MB")
print("Model Mode: EVALUATION")
print("Dropout During Evaluation: DISABLED")
print("Model Loading: PASSED")


# ============================================================
# 5. MODEL VERIFICATION
# ============================================================

print("\n5. MODEL VERIFICATION")
print("-" * 70)

sample_images, sample_labels = next(
    iter(test_loader)
)

with torch.inference_mode():

    sample_outputs = model(
        sample_images[:8].to(DEVICE)
    )

assert sample_outputs.shape == (8, NUM_CLASSES)

print("Input Shape:", sample_images[:8].shape)
print("Output Shape:", sample_outputs.shape)
print("Model Verification: PASSED")


# ============================================================
# 6. TEST INFERENCE
# ============================================================

print("\n6. TEST DATASET INFERENCE")
print("=" * 70)

criterion = nn.CrossEntropyLoss(
    reduction="sum"
)

all_labels = []
all_predictions = []
all_probabilities = []

total_loss = 0.0

if DEVICE.type == "mps":
    torch.mps.synchronize()

start_time = time.perf_counter()

with torch.inference_mode():

    for images, labels in tqdm(
        test_loader,
        desc="ResNet50 Testing"
    ):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(images)

        loss = criterion(logits, labels)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        total_loss += loss.item()

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

if DEVICE.type == "mps":
    torch.mps.synchronize()

inference_time = (
    time.perf_counter() - start_time
)

y_true = np.asarray(all_labels)
y_pred = np.asarray(all_predictions)

y_prob = np.concatenate(
    all_probabilities,
    axis=0
)

test_loss = total_loss / len(y_true)

print("\nInference: COMPLETED")
print("Total Predictions:", len(y_pred))
print("Probability Shape:", y_prob.shape)


# ============================================================
# 7. PROBABILITY VERIFICATION
# ============================================================

print("\n7. PROBABILITY VERIFICATION")
print("-" * 70)

assert y_prob.shape == (10000, 10)

assert np.isfinite(y_prob).all()

assert np.all(y_prob >= 0)
assert np.all(y_prob <= 1)

assert np.allclose(
    y_prob.sum(axis=1),
    1.0,
    atol=1e-5
)

assert np.array_equal(
    np.argmax(y_prob, axis=1),
    y_pred
)

print("Probability Shape: PASSED")
print("Probability Range: PASSED")
print("Probability Sum: PASSED")
print("Prediction Verification: PASSED")


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

print("\n8. MODEL PERFORMANCE")
print("=" * 70)

accuracy = accuracy_score(
    y_true, y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

test_log_loss = log_loss(
    y_true,
    y_prob,
    labels=CLASSES
)

correct = int(
    np.sum(y_true == y_pred)
)

incorrect = int(
    np.sum(y_true != y_pred)
)

average_inference_ms = (
    inference_time / len(y_true)
) * 1000

images_per_second = (
    len(y_true) / inference_time
)

print(f"Test Accuracy: {accuracy * 100:.4f}%")
print(f"Macro Precision: {precision:.6f}")
print(f"Macro Recall: {recall:.6f}")
print(f"Macro F1 Score: {macro_f1:.6f}")
print(f"Weighted F1 Score: {weighted_f1:.6f}")
print(f"Cross Entropy Loss: {test_loss:.6f}")
print(f"Log Loss: {test_log_loss:.6f}")

print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print(f"Inference Time: {inference_time:.2f} seconds")

print(
    f"Average Time per Image: "
    f"{average_inference_ms:.4f} ms"
)

print(
    f"Images per Second: "
    f"{images_per_second:.2f}"
)


# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

print("\n9. CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASSES
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {i}" for i in CLASSES],
    columns=[f"Predicted {i}" for i in CLASSES]
)

print(cm_df.to_string())

cm_df.to_csv(
    RESULTS_DIR / "Confusion Matrix.csv"
)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

ax.set_title(
    "ResNet50 - MNIST Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "Confusion Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nConfusion Matrix CSV: SAVED")
print("Confusion Matrix PNG: SAVED")


# ============================================================
# 10. CLASSIFICATION REPORT
# ============================================================

print("\n10. CLASSIFICATION REPORT")
print("=" * 70)

report_text = classification_report(
    y_true,
    y_pred,
    labels=CLASSES,
    digits=6,
    zero_division=0
)

print(report_text)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=CLASSES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(
    report_dict
).transpose()

report_df.to_csv(
    RESULTS_DIR / "Classification Report.csv"
)

with open(
    RESULTS_DIR / "Classification Report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report_text)

print("Classification Report CSV: SAVED")
print("Classification Report TXT: SAVED")


# ============================================================
# 11. PER CLASS PERFORMANCE
# ============================================================

print("\n11. PER CLASS PERFORMANCE")
print("=" * 70)

class_results = []

for digit in CLASSES:

    tp = int(cm[digit, digit])

    fp = int(
        cm[:, digit].sum() - tp
    )

    fn = int(
        cm[digit, :].sum() - tp
    )

    tn = int(
        cm.sum() - tp - fp - fn
    )

    class_results.append({
        "Class": digit,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Precision": report_dict[str(digit)]["precision"],
        "Recall": report_dict[str(digit)]["recall"],
        "F1 Score": report_dict[str(digit)]["f1-score"],
        "Support": int(
            report_dict[str(digit)]["support"]
        )
    })

class_df = pd.DataFrame(class_results)

print(
    class_df.round(6).to_string(index=False)
)

class_df.to_csv(
    RESULTS_DIR / "Per Class Performance.csv",
    index=False
)


# ============================================================
# 12. SAVE ALL PREDICTIONS
# ============================================================

print("\n12. SAVING PREDICTIONS")
print("-" * 70)

predictions_df = pd.DataFrame({
    "Original Test Index": test_indices,
    "Actual Label": y_true,
    "Predicted Label": y_pred,
    "Confidence": np.max(y_prob, axis=1),
    "Correct": y_true == y_pred
})

for digit in CLASSES:

    predictions_df[
        f"Probability {digit}"
    ] = y_prob[:, digit]

predictions_df.to_csv(
    RESULTS_DIR / "Test Predictions.csv",
    index=False
)

incorrect_df = predictions_df[
    predictions_df["Correct"] == False
]

incorrect_df.to_csv(
    RESULTS_DIR / "Incorrect Predictions.csv",
    index=False
)

print("All Test Predictions: SAVED")
print("Incorrect Predictions: SAVED")
print("Probabilities for All Classes: SAVED")


# ============================================================
# 13. GENERALIZATION ANALYSIS
# ============================================================

print("\n13. GENERALIZATION ANALYSIS")
print("=" * 70)

# Results from the completed training run.
# Best checkpoint: Epoch 14.

training_accuracy = 0.99956
validation_accuracy = 0.99540

training_f1 = 0.999563
validation_f1 = 0.995389

train_test_gap = (
    training_accuracy - accuracy
) * 100

validation_test_gap = (
    validation_accuracy - accuracy
) * 100

f1_gap = (
    training_f1 - macro_f1
) * 100

comparison_df = pd.DataFrame({
    "Dataset": [
        "Training",
        "Validation",
        "Testing"
    ],

    "Accuracy": [
        training_accuracy,
        validation_accuracy,
        accuracy
    ],

    "Macro F1": [
        training_f1,
        validation_f1,
        macro_f1
    ]
})

print(
    comparison_df.round(6).to_string(
        index=False
    )
)

print(
    f"\nTrain-Test Accuracy Gap: "
    f"{train_test_gap:.4f} pp"
)

print(
    f"Validation-Test Accuracy Gap: "
    f"{validation_test_gap:.4f} pp"
)

print(
    f"Train-Test Macro F1 Gap: "
    f"{f1_gap:.4f} pp"
)

comparison_df.to_csv(
    RESULTS_DIR / "Generalization Analysis.csv",
    index=False
)


# ============================================================
# 14. FINAL EVALUATION SUMMARY
# ============================================================

print("\n14. FINAL EVALUATION SUMMARY")
print("=" * 70)

summary = {
    "Model": "ResNet50",
    "Approach": "End to End Deep Learning",
    "Device": str(DEVICE),
    "Best Epoch": 14,
    "Test Images": len(y_true),
    "Total Parameters": total_parameters,
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": macro_f1,
    "Weighted F1": weighted_f1,
    "Cross Entropy Loss": test_loss,
    "Log Loss": test_log_loss,
    "Correct Predictions": correct,
    "Incorrect Predictions": incorrect,
    "Training Accuracy": training_accuracy,
    "Validation Accuracy": validation_accuracy,
    "Train Test Gap PP": train_test_gap,
    "Validation Test Gap PP": validation_test_gap,
    "Train Test Macro F1 Gap PP": f1_gap,
    "Inference Time Seconds": inference_time,
    "Average Inference Time MS": average_inference_ms,
    "Images per Second": images_per_second,
    "Model Size MB": model_size,
    "Test Dataset Used During Training": False
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    RESULTS_DIR / "Evaluation Summary.csv",
    index=False
)

print(
    summary_df.transpose().to_string(
        header=False
    )
)

print("\nResults Directory:", RESULTS_DIR)

print("\n" + "=" * 70)
print("RESNET50 EVALUATION: COMPLETED")
print("=" * 70)