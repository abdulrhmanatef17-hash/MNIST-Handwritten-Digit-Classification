
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURES_DIR = BASE_DIR / "Features" / "ResNet50"

MODELS_DIR = BASE_DIR / "Models" / "Approach 1"

RESULTS_DIR = BASE_DIR / "Results" / "SVM Evaluation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "SVM Pipeline.joblib"

TEST_PATH = FEATURES_DIR / "Test Features.csv"

CLASSES = np.arange(10)

TRAINING_ACCURACY = 0.99424
VALIDATION_ACCURACY = 0.97230

BATCH_SIZE = 500

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 1 - SVM EVALUATION")
print("=" * 70)

print("\nEvaluation Device: CPU")
print("Model: ResNet50 + SVM")
print("Dataset: Independent Test Dataset")

# ==========================================================
# 1. LOADING SAVED MODEL
# ==========================================================

print("\n1. LOADING SAVED MODEL")
print("-" * 70)

assert MODEL_PATH.exists(), "Saved model not found"

model = joblib.load(MODEL_PATH)

model_size = MODEL_PATH.stat().st_size / (1024 ** 2)

print("Model Loaded: PASSED")
print("Model Path:", MODEL_PATH)
print(f"Model Size: {model_size:.2f} MB")

assert np.array_equal(model.classes_, CLASSES)

print("Class Order: PASSED")

# ==========================================================
# 2. LOADING TEST FEATURES
# ==========================================================

print("\n2. LOADING TEST FEATURES")
print("-" * 70)

assert TEST_PATH.exists(), "Test features not found"

test_df = pd.read_csv(TEST_PATH)

# Identify metadata columns
column_map = {
    str(col).lower().replace("_", "").replace(" ", ""): col
    for col in test_df.columns
}

id_column = column_map["imageid"]
label_column = column_map["label"]

feature_columns = [
    col for col in test_df.columns
    if col not in [id_column, label_column]
]

image_ids = test_df[id_column].to_numpy()

X_test = test_df[feature_columns].to_numpy(
    dtype=np.float64
)

y_test = test_df[label_column].to_numpy(
    dtype=np.int64
)

print("Test Images:", len(X_test))
print("Features per Image:", X_test.shape[1])
print("Feature Shape:", X_test.shape)
print("Label Shape:", y_test.shape)

assert X_test.shape == (10000, 2048)
assert y_test.shape == (10000,)
assert np.isfinite(X_test).all()
assert len(np.unique(image_ids)) == 10000
assert np.array_equal(np.unique(y_test), CLASSES)

if hasattr(model, "n_features_in_"):
    assert model.n_features_in_ == X_test.shape[1]

if hasattr(model, "feature_names_in_"):
    assert list(model.feature_names_in_) == feature_columns

print("Feature Verification: PASSED")

print("\nClass Distribution:")

for digit in CLASSES:
    count = np.sum(y_test == digit)
    print(f"Class {digit}: {count}")

# Preserve column names if required by pipeline
if hasattr(model, "feature_names_in_"):
    X_input = test_df[feature_columns]
else:
    X_input = X_test

# ==========================================================
# 3. TEST PREDICTION
# ==========================================================

print("\n3. TEST PREDICTION")
print("=" * 70)

predictions = []

start_time = time.perf_counter()

for start in range(0, len(X_test), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(X_test))

    if isinstance(X_input, pd.DataFrame):
        batch = X_input.iloc[start:end]
    else:
        batch = X_input[start:end]

    batch_predictions = model.predict(batch)

    predictions.append(batch_predictions)

    print(
        f"Predicted: {end}/{len(X_test)}",
        flush=True
    )

prediction_time = time.perf_counter() - start_time

y_pred = np.concatenate(predictions)

print("\nPrediction: COMPLETED")
print(f"Prediction Time: {prediction_time:.2f} seconds")

# ==========================================================
# 4. PREDICTION PROBABILITIES
# ==========================================================

print("\n4. PREDICTION PROBABILITIES")
print("=" * 70)

probability_batches = []

start_time = time.perf_counter()

for start in range(0, len(X_test), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(X_test))

    if isinstance(X_input, pd.DataFrame):
        batch = X_input.iloc[start:end]
    else:
        batch = X_input[start:end]

    batch_probabilities = model.predict_proba(batch)

    probability_batches.append(batch_probabilities)

    print(
        f"Probabilities: {end}/{len(X_test)}",
        flush=True
    )

probability_time = time.perf_counter() - start_time

y_prob = np.concatenate(
    probability_batches,
    axis=0
)

assert y_prob.shape == (10000, 10)
assert np.isfinite(y_prob).all()
assert np.all(y_prob >= 0)
assert np.all(y_prob <= 1)
assert np.allclose(y_prob.sum(axis=1), 1.0)

predicted_indices = np.searchsorted(
    CLASSES, y_pred
)

confidence = y_prob[
    np.arange(len(y_pred)),
    predicted_indices
]

probability_predictions = CLASSES[
    np.argmax(y_prob, axis=1)
]

disagreements = np.sum(
    probability_predictions != y_pred
)

print("\nProbability Shape:", y_prob.shape)
print("Probability Verification: PASSED")

print(
    "Prediction vs Probability Argmax Disagreements:",
    disagreements
)

print(
    f"Probability Time: {probability_time:.2f} seconds"
)

# ==========================================================
# 5. PERFORMANCE METRICS
# ==========================================================

print("\n5. TEST PERFORMANCE")
print("=" * 70)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

test_log_loss = log_loss(
    y_test,
    y_prob,
    labels=CLASSES
)

correct_predictions = int(
    np.sum(y_test == y_pred)
)

incorrect_predictions = int(
    np.sum(y_test != y_pred)
)

print(f"Test Accuracy: {accuracy * 100:.4f}%")
print(f"Macro Precision: {precision:.6f}")
print(f"Macro Recall: {recall:.6f}")
print(f"Macro F1: {f1:.6f}")
print(f"Log Loss: {test_log_loss:.6f}")

print("Correct Predictions:", correct_predictions)
print("Incorrect Predictions:", incorrect_predictions)

print(
    f"Mean Prediction Confidence: "
    f"{confidence.mean() * 100:.4f}%"
)

# ==========================================================
# 6. CONFUSION MATRIX
# ==========================================================

print("\n6. CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=CLASSES
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {i}" for i in CLASSES],
    columns=[f"Predicted {i}" for i in CLASSES]
)

print(cm_df.to_string())

# Save CSV
cm_df.to_csv(
    RESULTS_DIR / "Confusion Matrix.csv"
)

# Save PNG
fig, ax = plt.subplots(figsize=(11, 9))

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
    "ResNet50 + SVM - Test Confusion Matrix",
    fontsize=15
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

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
# 7. CLASSIFICATION REPORT
# ==========================================================

print("\n7. CLASSIFICATION REPORT")
print("=" * 70)

report_text = classification_report(
    y_test,
    y_pred,
    labels=CLASSES,
    digits=6,
    zero_division=0
)

print(report_text)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=CLASSES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    RESULTS_DIR / "Classification Report.csv"
)

with open(
    RESULTS_DIR / "Classification Report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report_text)

print("Classification Report: SAVED")

# ==========================================================
# 8. PER CLASS PERFORMANCE
# ==========================================================

print("\n8. PER CLASS PERFORMANCE")
print("=" * 70)

class_results = []

for i in CLASSES:

    tp = int(cm[i, i])

    fn = int(cm[i, :].sum() - tp)

    fp = int(cm[:, i].sum() - tp)

    tn = int(cm.sum() - tp - fn - fp)

    support = tp + fn

    class_accuracy = (
        tp / support if support else 0
    )

    class_results.append({
        "Class": int(i),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Support": support,
        "Correct Predictions": tp,
        "Incorrect Predictions": fn,
        "Class Accuracy": class_accuracy,
        "Class Accuracy Percentage":
            class_accuracy * 100,
        "Precision": report_dict[str(i)]["precision"],
        "Recall": report_dict[str(i)]["recall"],
        "F1 Score": report_dict[str(i)]["f1-score"]
    })

class_df = pd.DataFrame(class_results)

print(
    class_df.round(6).to_string(index=False)
)

class_df.to_csv(
    RESULTS_DIR / "Per Class Performance.csv",
    index=False
)

best_class = class_df.loc[
    class_df["Class Accuracy"].idxmax()
]

worst_class = class_df.loc[
    class_df["Class Accuracy"].idxmin()
]

print(
    f"\nBest Classified Digit: "
    f"{int(best_class['Class'])}"
)

print(
    f"Best Class Accuracy: "
    f"{best_class['Class Accuracy Percentage']:.4f}%"
)

print(
    f"Worst Classified Digit: "
    f"{int(worst_class['Class'])}"
)

print(
    f"Worst Class Accuracy: "
    f"{worst_class['Class Accuracy Percentage']:.4f}%"
)

# ==========================================================
# 9. SAVING INDIVIDUAL PREDICTIONS
# ==========================================================

print("\n9. SAVING INDIVIDUAL PREDICTIONS")
print("-" * 70)

predictions_df = pd.DataFrame({
    "Image ID": image_ids,
    "Actual Label": y_test,
    "Predicted Label": y_pred,
    "Correct": y_test == y_pred,
    "Confidence": confidence,
    "Confidence Percentage": confidence * 100,
    "Probability Argmax Label": probability_predictions
})

for digit in CLASSES:

    predictions_df[
        f"Probability {digit}"
    ] = y_prob[:, digit]

predictions_df.to_csv(
    RESULTS_DIR / "Test Predictions.csv",
    index=False
)

misclassified_df = predictions_df[
    predictions_df["Correct"] == False
]

misclassified_df.to_csv(
    RESULTS_DIR / "Misclassified Images.csv",
    index=False
)

print("Test Predictions: SAVED")
print("Misclassified Images: SAVED")

# ==========================================================
# 10. GENERALIZATION ANALYSIS
# ==========================================================

print("\n10. GENERALIZATION ANALYSIS")
print("=" * 70)

train_validation_gap = (
    TRAINING_ACCURACY - VALIDATION_ACCURACY
) * 100

train_test_gap = (
    TRAINING_ACCURACY - accuracy
) * 100

validation_test_gap = (
    VALIDATION_ACCURACY - accuracy
) * 100

print(
    f"Training Accuracy: "
    f"{TRAINING_ACCURACY * 100:.4f}%"
)

print(
    f"Validation Accuracy: "
    f"{VALIDATION_ACCURACY * 100:.4f}%"
)

print(f"Testing Accuracy: {accuracy * 100:.4f}%")

print(
    f"Train-Validation Gap: "
    f"{train_validation_gap:.4f} pp"
)

print(
    f"Train-Test Gap: "
    f"{train_test_gap:.4f} pp"
)

print(
    f"Validation-Test Gap: "
    f"{validation_test_gap:.4f} pp"
)

generalization_df = pd.DataFrame({
    "Dataset": [
        "Training",
        "Validation",
        "Testing"
    ],
    "Images": [
        50000,
        10000,
        10000
    ],
    "Accuracy": [
        TRAINING_ACCURACY,
        VALIDATION_ACCURACY,
        accuracy
    ],
    "Accuracy Percentage": [
        TRAINING_ACCURACY * 100,
        VALIDATION_ACCURACY * 100,
        accuracy * 100
    ]
})

generalization_df.to_csv(
    RESULTS_DIR / "Generalization Analysis.csv",
    index=False
)

# ==========================================================
# 11. INFERENCE TIME
# ==========================================================

print("\n11. INFERENCE TIME")
print("=" * 70)

prediction_ms = (
    prediction_time / len(X_test)
) * 1000

probability_ms = (
    probability_time / len(X_test)
) * 1000

throughput = len(X_test) / prediction_time

print(
    f"Total Prediction Time: "
    f"{prediction_time:.4f} seconds"
)

print(
    f"Total Probability Time: "
    f"{probability_time:.4f} seconds"
)

print(
    f"Prediction Time per Image: "
    f"{prediction_ms:.4f} ms"
)

print(
    f"Probability Time per Image: "
    f"{probability_ms:.4f} ms"
)

print(
    f"Prediction Throughput: "
    f"{throughput:.2f} images/second"
)

print("Timing Scope: SVM Pipeline Only")
print("ResNet50 Feature Extraction: EXCLUDED")

# ==========================================================
# 12. FINAL EVALUATION SUMMARY
# ==========================================================

summary = {
    "Model": "ResNet50 + SVM",
    "Approach": "Feature Extraction + Machine Learning",
    "Evaluation Device": "CPU",
    "Kernel": "RBF",
    "C": 10,
    "Gamma": 0.0001,
    "Test Images": len(y_test),
    "Original Features": 2048,
    "Selected Features": 2044,
    "Training Accuracy": TRAINING_ACCURACY,
    "Validation Accuracy": VALIDATION_ACCURACY,
    "Test Accuracy": accuracy,
    "Test Accuracy Percentage": accuracy * 100,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1,
    "Log Loss": test_log_loss,
    "Correct Predictions": correct_predictions,
    "Incorrect Predictions": incorrect_predictions,
    "Train Validation Gap PP": train_validation_gap,
    "Train Test Gap PP": train_test_gap,
    "Validation Test Gap PP": validation_test_gap,
    "Prediction Time Seconds": prediction_time,
    "Probability Time Seconds": probability_time,
    "Prediction Time Per Image MS": prediction_ms,
    "Probability Time Per Image MS": probability_ms,
    "Prediction Throughput": throughput,
    "Mean Confidence": confidence.mean(),
    "Probability Argmax Disagreements": disagreements,
    "Model Size MB": model_size
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    RESULTS_DIR / "Evaluation Summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("SVM EVALUATION SUMMARY")
print("=" * 70)

print(
    summary_df.transpose().to_string(
        header=False
    )
)

print("\nResults Directory:", RESULTS_DIR)

print("\nModel Retrained: NO")
print("Test Dataset Used for Training: NO")
print("Hyperparameters Modified: NO")

print("\n" + "=" * 70)
print("SVM EVALUATION: COMPLETED")
print("=" * 70)
