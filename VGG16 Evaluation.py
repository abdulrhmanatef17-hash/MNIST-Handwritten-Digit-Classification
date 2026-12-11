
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


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "Dataset"
SPLITS_DIR = DATASET_DIR / "Splits"

MODEL_PATH = (
    BASE_DIR
    / "Models"
    / "Approach 2"
    / "VGG16"
    / "Best VGG16.pth"
)

TRAINING_RESULTS_DIR = (
    BASE_DIR / "Results" / "VGG16 Training"
)

RESULTS_DIR = (
    BASE_DIR / "Results" / "VGG16 Evaluation"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BATCH_SIZE = 128

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

assert MODEL_PATH.exists(), "Model not found."

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

IMAGE_SIZE = checkpoint["image_size"]
NUM_CLASSES = checkpoint["num_classes"]
DROPOUT = checkpoint["dropout"]
BEST_EPOCH = checkpoint["epoch"]

MEAN = checkpoint["mean"]
STD = checkpoint["std"]

CLASSES = list(range(NUM_CLASSES))

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 2 - VGG16 EVALUATION")
print("=" * 70)

print("\n1. EVALUATION CONFIGURATION")
print("-" * 70)

print("Device:", DEVICE)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Number of Classes:", NUM_CLASSES)
print("Best Epoch:", BEST_EPOCH)
print("Model Path:", MODEL_PATH)
print("Results Directory:", RESULTS_DIR)


# ==========================================================
# 2. IMAGE PREPROCESSING
# ==========================================================

print("\n2. IMAGE PREPROCESSING")
print("-" * 70)

test_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.Grayscale(
        num_output_channels=3
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])

print("Data Augmentation: DISABLED")
print("ImageNet Normalization: ENABLED")


# ==========================================================
# 3. LOAD TEST DATASET
# ==========================================================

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

assert len(test_indices) == 10000

assert len(
    np.unique(test_indices)
) == 10000

assert np.array_equal(
    np.sort(test_indices),
    np.arange(len(original_test_dataset))
)

test_dataset = Subset(
    original_test_dataset,
    test_indices.tolist()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print(
    "Original Test Images:",
    len(original_test_dataset)
)

print(
    "Selected Test Images:",
    len(test_dataset)
)

print("Test Batches:", len(test_loader))
print("Test Dataset Verification: PASSED")


# ==========================================================
# 4. REBUILD MODIFIED VGG16
# ==========================================================

print("\n4. LOADING BEST VGG16 MODEL")
print("-" * 70)

# No internet connection required.

model = models.vgg16(
    weights=None
)

model.avgpool = nn.AdaptiveAvgPool2d(
    (1, 1)
)

model.classifier = nn.Sequential(

    nn.Dropout(p=DROPOUT),

    nn.Linear(
        512,
        NUM_CLASSES
    )
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)

model.eval()

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

model_size = (
    MODEL_PATH.stat().st_size
    / (1024 ** 2)
)

assert total_parameters == 14719818

print("Model: Modified VGG16")
print("Checkpoint: Best VGG16")
print("Best Epoch:", BEST_EPOCH)
print("Pooling: Global Average Pooling")
print("Total Parameters:", total_parameters)

print(
    f"Model Size: {model_size:.2f} MiB"
)

print("Model Mode: EVALUATION")
print("Dropout During Evaluation: DISABLED")
print("Model Loading: PASSED")


# ==========================================================
# 5. MODEL VERIFICATION
# ==========================================================

print("\n5. MODEL VERIFICATION")
print("-" * 70)

sample_images, sample_labels = next(
    iter(test_loader)
)

with torch.inference_mode():

    sample_outputs = model(
        sample_images[:8].to(DEVICE)
    )

assert sample_outputs.shape == (
    8,
    NUM_CLASSES
)

assert torch.isfinite(
    sample_outputs
).all().item()

print(
    "Input Shape:",
    sample_images[:8].shape
)

print(
    "Output Shape:",
    sample_outputs.shape
)

print("Model Verification: PASSED")


# ==========================================================
# 6. TEST DATASET INFERENCE
# ==========================================================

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

        desc="VGG16 Testing",

        unit="batch"

    ):

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = probabilities.argmax(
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


# ==========================================================
# 7. PROBABILITY VERIFICATION
# ==========================================================

print("\n7. PROBABILITY VERIFICATION")
print("-" * 70)

assert len(y_true) == 10000

assert len(y_pred) == 10000

assert y_prob.shape == (
    10000,
    NUM_CLASSES
)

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

expected_labels = (
    original_test_dataset.targets.numpy()[
        test_indices
    ]
)

assert np.array_equal(
    expected_labels,
    y_true
)

print("Probability Shape: PASSED")
print("Probability Range: PASSED")
print("Probability Sum: PASSED")
print("Prediction Verification: PASSED")
print("Test Label Alignment: PASSED")


# ==========================================================
# 8. PERFORMANCE METRICS
# ==========================================================

print("\n8. MODEL PERFORMANCE")
print("=" * 70)

accuracy = accuracy_score(
    y_true,
    y_pred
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

print(
    f"Test Accuracy: {accuracy * 100:.4f}%"
)

print(
    f"Macro Precision: {precision:.6f}"
)

print(
    f"Macro Recall: {recall:.6f}"
)

print(
    f"Macro F1 Score: {macro_f1:.6f}"
)

print(
    f"Weighted F1 Score: {weighted_f1:.6f}"
)

print(
    f"Cross Entropy Loss: {test_loss:.6f}"
)

print(
    f"Log Loss: {test_log_loss:.6f}"
)

print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print(
    f"Inference Time: {inference_time:.2f} seconds"
)

print(
    f"Average Time per Image: "
    f"{average_inference_ms:.4f} ms"
)

print(
    f"Images per Second: "
    f"{images_per_second:.2f}"
)


# ==========================================================
# 9. CONFUSION MATRIX
# ==========================================================

print("\n9. CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASSES
)

cm_df = pd.DataFrame(

    cm,

    index=[
        f"Actual {i}"
        for i in CLASSES
    ],

    columns=[
        f"Predicted {i}"
        for i in CLASSES
    ]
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
    "VGG16 - MNIST Test Confusion Matrix"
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


# ==========================================================
# 10. CLASSIFICATION REPORT
# ==========================================================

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


# ==========================================================
# 11. PER CLASS PERFORMANCE
# ==========================================================

print("\n11. PER CLASS PERFORMANCE")
print("=" * 70)

class_results = []

for digit in CLASSES:

    tp = int(
        cm[digit, digit]
    )

    fp = int(
        cm[:, digit].sum() - tp
    )

    fn = int(
        cm[digit, :].sum() - tp
    )

    tn = int(
        cm.sum() - tp - fp - fn
    )

    class_precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    class_recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    class_f1 = (

        2 * class_precision * class_recall
        / (class_precision + class_recall)

        if class_precision + class_recall > 0

        else 0.0
    )

    class_results.append({

        "Class": digit,

        "TP": tp,

        "FP": fp,

        "TN": tn,

        "FN": fn,

        "Precision": class_precision,

        "Recall": class_recall,

        "F1 Score": class_f1,

        "Support": tp + fn
    })

class_df = pd.DataFrame(
    class_results
)

print(
    class_df.round(6).to_string(
        index=False
    )
)

class_df.to_csv(

    RESULTS_DIR / "Per Class Performance.csv",

    index=False
)


# ==========================================================
# 12. METRICS CONSISTENCY VERIFICATION
# ==========================================================

print("\n12. METRICS CONSISTENCY VERIFICATION")
print("=" * 70)

# Verify total number of samples.

assert cm.sum() == len(y_true)

# Verify correct and incorrect predictions.

assert np.trace(cm) == correct

assert cm.sum() - np.trace(cm) == incorrect

assert correct + incorrect == len(y_true)

# Verify accuracy from confusion matrix.

assert np.isclose(

    np.trace(cm) / cm.sum(),

    accuracy,

    atol=1e-12
)

# Verify actual class distribution.

assert np.array_equal(

    cm.sum(axis=1),

    np.bincount(
        y_true,
        minlength=NUM_CLASSES
    )
)

# Verify predicted class distribution.

assert np.array_equal(

    cm.sum(axis=0),

    np.bincount(
        y_pred,
        minlength=NUM_CLASSES
    )
)

# Verify all per-class metrics.

for row in class_results:

    digit = row["Class"]

    assert (

        row["TP"]
        + row["FP"]
        + row["TN"]
        + row["FN"]

    ) == len(y_true)

    assert np.isclose(

        row["Precision"],

        report_dict[str(digit)]["precision"],

        atol=1e-12
    )

    assert np.isclose(

        row["Recall"],

        report_dict[str(digit)]["recall"],

        atol=1e-12
    )

    assert np.isclose(

        row["F1 Score"],

        report_dict[str(digit)]["f1-score"],

        atol=1e-12
    )

    assert (

        row["Support"]

        == report_dict[str(digit)]["support"]
    )

# Verify macro metrics.

assert np.isclose(

    class_df["Precision"].mean(),

    precision,

    atol=1e-12
)

assert np.isclose(

    class_df["Recall"].mean(),

    recall,

    atol=1e-12
)

assert np.isclose(

    class_df["F1 Score"].mean(),

    macro_f1,

    atol=1e-12
)

assert np.isclose(

    report_dict["accuracy"],

    accuracy,

    atol=1e-12
)

assert class_df["FP"].sum() == incorrect

assert class_df["FN"].sum() == incorrect

print("Total Samples Verification: PASSED")
print("Correct Predictions Verification: PASSED")
print("Incorrect Predictions Verification: PASSED")
print("Accuracy Verification: PASSED")
print("Class Distribution Verification: PASSED")
print("TP FP TN FN Verification: PASSED")
print("Precision Verification: PASSED")
print("Recall Verification: PASSED")
print("F1 Score Verification: PASSED")
print("Macro Metrics Verification: PASSED")
print("Classification Report Verification: PASSED")

print("\nALL METRICS CONSISTENCY CHECKS: PASSED")


# ==========================================================
# 13. SAVE ALL PREDICTIONS
# ==========================================================

print("\n13. SAVING PREDICTIONS")
print("-" * 70)

predictions_df = pd.DataFrame({

    "Original Test Index": test_indices,

    "Actual Label": y_true,

    "Predicted Label": y_pred,

    "Confidence": np.max(
        y_prob,
        axis=1
    ),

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

incorrect_df = predictions_df.loc[

    ~predictions_df["Correct"]

].copy()

assert len(incorrect_df) == incorrect

incorrect_df.to_csv(

    RESULTS_DIR / "Incorrect Predictions.csv",

    index=False
)

print("All Test Predictions: SAVED")
print("Incorrect Predictions: SAVED")
print("Probabilities for All Classes: SAVED")


# ==========================================================
# 14. MISCLASSIFICATION ANALYSIS
# ==========================================================

print("\n14. MISCLASSIFICATION ANALYSIS")
print("=" * 70)

error_pairs = []

for actual in CLASSES:

    for predicted in CLASSES:

        if actual != predicted:

            count = int(
                cm[actual, predicted]
            )

            if count > 0:

                error_pairs.append({

                    "Actual Label": actual,

                    "Predicted Label": predicted,

                    "Error Count": count
                })

errors_df = pd.DataFrame(

    error_pairs,

    columns=[
        "Actual Label",
        "Predicted Label",
        "Error Count"
    ]
)

errors_df = errors_df.sort_values(

    by="Error Count",

    ascending=False
)

assert errors_df["Error Count"].sum() == incorrect

print(
    errors_df.to_string(index=False)
)

errors_df.to_csv(

    RESULTS_DIR / "Misclassification Analysis.csv",

    index=False
)

print("\nMisclassification Analysis: SAVED")


# ==========================================================
# 15. GENERALIZATION ANALYSIS
# ==========================================================

print("\n15. GENERALIZATION ANALYSIS")
print("=" * 70)

# Read actual saved training results.
# No hardcoded training metrics.

training_summary = pd.read_csv(

    TRAINING_RESULTS_DIR
    / "Training Summary.csv"

).iloc[0]

assert int(
    training_summary["Best Epoch"]
) == BEST_EPOCH

assert int(
    training_summary["Total Parameters"]
) == total_parameters

training_accuracy = float(
    training_summary["Training Accuracy"]
)

validation_accuracy = float(
    training_summary["Validation Accuracy"]
)

training_f1 = float(
    training_summary["Training Macro F1"]
)

validation_f1 = float(
    training_summary["Validation Macro F1"]
)

training_loss = float(
    training_summary["Training Loss"]
)

validation_loss = float(
    training_summary["Validation Loss"]
)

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
    ],

    "Loss": [

        training_loss,

        validation_loss,

        test_loss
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


# ==========================================================
# 16. FINAL EVALUATION SUMMARY
# ==========================================================

print("\n16. FINAL EVALUATION SUMMARY")
print("=" * 70)

summary = {

    "Model": "Modified VGG16",

    "Approach": "End to End Deep Learning",

    "Device": str(DEVICE),

    "Best Epoch": BEST_EPOCH,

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

    "Average Inference Time MS":
        average_inference_ms,

    "Images per Second": images_per_second,

    "Model Size MB": model_size,

    "Training Time Seconds": float(

        training_summary["Training Time Seconds"]
    ),

    "Completed Epochs": int(

        training_summary["Completed Epochs"]
    ),

    "Metrics Consistency": "PASSED",

    "Test Dataset Used During Training": False
}

summary_df = pd.DataFrame(
    [summary]
)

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
print("VGG16 EVALUATION: COMPLETED")
print("=" * 70)
