
from pathlib import Path
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

FEATURES_DIR = BASE_DIR / "Features" / "ResNet50"
MODELS_DIR = BASE_DIR / "Models" / "Approach 1"
RESULTS_DIR = BASE_DIR / "Results" / "SVM Training"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FEATURE_SIZE = 2048
TUNING_SIZE = 10000

C_VALUES = [0.1, 1, 10]

GAMMA_VALUES = [
    "scale",
    0.0001,
    0.001
]

FEATURE_COLUMNS = [
    f"Feature {i + 1}"
    for i in range(FEATURE_SIZE)
]

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 1 - SVM TRAINING")
print("=" * 70)

print("\nTraining Device: CPU")
print("Kernel: RBF")
print("Random Seed:", SEED)


# ==========================================================
# 1. LOAD FEATURES
# ==========================================================

print("\n1. LOADING FEATURES")
print("-" * 70)


def load_features(split):

    file_path = (
        FEATURES_DIR / f"{split} Features.csv"
    )

    dtype_map = {
        column: np.float32
        for column in FEATURE_COLUMNS
    }

    df = pd.read_csv(
        file_path,
        usecols=FEATURE_COLUMNS + ["Label"],
        dtype=dtype_map
    )

    X = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    y = df["Label"].to_numpy(
        dtype=np.int64
    )

    assert X.shape[1] == FEATURE_SIZE
    assert np.isfinite(X).all()
    assert np.isin(y, np.arange(10)).all()

    return X, y


X_train, y_train = load_features("Train")

X_val, y_val = load_features("Validation")

assert X_train.shape == (50000, 2048)
assert X_val.shape == (10000, 2048)

print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)

print("Testing Dataset: NOT LOADED")


# ==========================================================
# 2. CREATE TUNING SUBSET
# ==========================================================

print("\n2. CREATING TUNING SUBSET")
print("-" * 70)

tuning_indices, _ = train_test_split(
    np.arange(len(X_train)),
    train_size=TUNING_SIZE,
    stratify=y_train,
    random_state=SEED
)

X_tune = X_train[tuning_indices]
y_tune = y_train[tuning_indices]

print("Tuning Training Images:", len(X_tune))
print("Validation Images:", len(X_val))


# ==========================================================
# 3. HYPERPARAMETER TUNING
# ==========================================================

print("\n3. HYPERPARAMETER TUNING")
print("=" * 70)

# Fit preprocessing on tuning training data only
tuning_selector = VarianceThreshold(
    threshold=0.0
)

X_tune_selected = tuning_selector.fit_transform(
    X_tune
)

X_val_selected = tuning_selector.transform(
    X_val
)

tuning_scaler = StandardScaler()

X_tune_scaled = tuning_scaler.fit_transform(
    X_tune_selected
)

X_val_scaled = tuning_scaler.transform(
    X_val_selected
)

tuning_results = []

best_score = -1
best_c = None
best_gamma = None

total_trials = (
    len(C_VALUES) * len(GAMMA_VALUES)
)

trial = 0

tuning_start = time.perf_counter()

for c in C_VALUES:

    for gamma in GAMMA_VALUES:

        trial += 1

        print(
            f"\nTrial {trial}/{total_trials}",
            flush=True
        )

        print("C:", c)
        print("Gamma:", gamma)

        start_time = time.perf_counter()

        candidate = SVC(
            kernel="rbf",
            C=c,
            gamma=gamma,
            probability=False,
            cache_size=2048,
            random_state=SEED
        )

        candidate.fit(
            X_tune_scaled,
            y_tune
        )

        fit_time = (
            time.perf_counter() - start_time
        )

        predictions = candidate.predict(
            X_val_scaled
        )

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro"
        )

        print(
            "Validation Accuracy:",
            f"{accuracy * 100:.4f}%"
        )

        print(
            "Validation Macro F1:",
            f"{macro_f1:.6f}"
        )

        print(
            "Fit Time:",
            round(fit_time, 2),
            "seconds"
        )

        tuning_results.append({
            "Trial": trial,
            "C": c,
            "Gamma": gamma,
            "Validation Accuracy": accuracy,
            "Validation Macro F1": macro_f1,
            "Fit Time Seconds": fit_time
        })

        # Save progress after every trial
        pd.DataFrame(tuning_results).to_csv(
            RESULTS_DIR /
            "Hyperparameter Tuning.csv",
            index=False
        )

        if macro_f1 > best_score:

            best_score = macro_f1
            best_c = c
            best_gamma = gamma

            print("New Best Configuration")

        del candidate


tuning_time = (
    time.perf_counter() - tuning_start
)

print("\nBEST HYPERPARAMETERS")
print("-" * 70)

print("Best C:", best_c)
print("Best Gamma:", best_gamma)
print("Best Validation Macro F1:", best_score)
print("Total Tuning Time:", round(tuning_time, 2))


# ==========================================================
# 4. CREATE FINAL SVM PIPELINE
# ==========================================================

print("\n4. CREATING FINAL SVM PIPELINE")
print("-" * 70)

final_model = Pipeline([

    (
        "feature_selection",
        VarianceThreshold(threshold=0.0)
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "svm",
        SVC(
            kernel="rbf",
            C=best_c,
            gamma=best_gamma,
            probability=True,
            cache_size=2048,
            random_state=SEED,
            verbose=True
        )
    )
])

print("Kernel: RBF")
print("C:", best_c)
print("Gamma:", best_gamma)
print("Probability: ENABLED")


# ==========================================================
# 5. TRAIN FINAL MODEL
# ==========================================================

print("\n5. TRAINING FINAL SVM")
print("=" * 70)

print("Training Images:", len(X_train))

print(
    "Training and probability calibration started...",
    flush=True
)

training_start = time.perf_counter()

final_model.fit(
    X_train,
    y_train
)

training_time = (
    time.perf_counter() - training_start
)

selector = final_model.named_steps[
    "feature_selection"
]

svm = final_model.named_steps["svm"]

selected_features = int(
    selector.get_support().sum()
)

removed_features = (
    FEATURE_SIZE - selected_features
)

print("\nFinal Training: COMPLETED")

print("Original Features:", FEATURE_SIZE)
print("Selected Features:", selected_features)
print("Removed Features:", removed_features)

print(
    "Training Time:",
    round(training_time, 2),
    "seconds"
)

print(
    "Total Support Vectors:",
    len(svm.support_)
)


# ==========================================================
# 6. TRAINING AND VALIDATION PERFORMANCE
# ==========================================================

print("\n6. MODEL PERFORMANCE")
print("=" * 70)


def calculate_metrics(name, X, y):

    start_time = time.perf_counter()

    predictions = final_model.predict(X)

    prediction_time = (
        time.perf_counter() - start_time
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

    precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"\n{name.upper()} RESULTS")
    print("-" * 70)

    print("Accuracy:", f"{accuracy * 100:.4f}%")
    print("Precision:", f"{precision:.6f}")
    print("Recall:", f"{recall:.6f}")
    print("Macro F1:", f"{macro_f1:.6f}")

    print(
        "Prediction Time:",
        round(prediction_time, 2),
        "seconds"
    )

    return {
        "Dataset": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": macro_f1,
        "Prediction Time Seconds": prediction_time
    }


train_metrics = calculate_metrics(
    "Training",
    X_train,
    y_train
)

validation_metrics = calculate_metrics(
    "Validation",
    X_val,
    y_val
)

metrics_df = pd.DataFrame([
    train_metrics,
    validation_metrics
])

metrics_df.to_csv(
    RESULTS_DIR /
    "Training Validation Metrics.csv",
    index=False
)


# ==========================================================
# 7. OVERFITTING ANALYSIS
# ==========================================================

print("\n7. OVERFITTING ANALYSIS")
print("-" * 70)

accuracy_gap = (
    train_metrics["Accuracy"]
    - validation_metrics["Accuracy"]
) * 100

f1_gap = (
    train_metrics["Macro F1"]
    - validation_metrics["Macro F1"]
) * 100

print(
    "Training Accuracy:",
    f"{train_metrics['Accuracy'] * 100:.4f}%"
)

print(
    "Validation Accuracy:",
    f"{validation_metrics['Accuracy'] * 100:.4f}%"
)

print(
    "Accuracy Gap:",
    f"{accuracy_gap:.4f} percentage points"
)

print(
    "Macro F1 Gap:",
    f"{f1_gap:.4f} percentage points"
)

if accuracy_gap > 5:

    status = "HIGH GENERALIZATION GAP"

elif accuracy_gap > 2:

    status = "MODERATE GENERALIZATION GAP"

else:

    status = "LOW GENERALIZATION GAP"

print("Gap Assessment:", status)

pd.DataFrame([{
    "Training Accuracy":
        train_metrics["Accuracy"],

    "Validation Accuracy":
        validation_metrics["Accuracy"],

    "Accuracy Gap Percentage Points":
        accuracy_gap,

    "Macro F1 Gap Percentage Points":
        f1_gap,

    "Gap Assessment":
        status

}]).to_csv(
    RESULTS_DIR / "Overfitting Analysis.csv",
    index=False
)


# ==========================================================
# 8. SAVE FINAL MODEL
# ==========================================================

print("\n8. SAVING FINAL MODEL")
print("-" * 70)

model_path = (
    MODELS_DIR / "SVM Pipeline.joblib"
)

joblib.dump(
    final_model,
    model_path
)

model_size = (
    model_path.stat().st_size / (1024 ** 2)
)

print("Model Saved:", model_path)
print("Model Size:", round(model_size, 2), "MB")


# ==========================================================
# 9. VERIFY PROBABILITY OUTPUT
# ==========================================================

print("\n9. PROBABILITY VERIFICATION")
print("-" * 70)

probabilities = final_model.predict_proba(
    X_val[:5]
)

assert probabilities.shape == (5, 10)

assert np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-6
)

assert np.array_equal(
    final_model.classes_,
    np.arange(10)
)

print("Probability Shape:", probabilities.shape)
print("Probability Sum: PASSED")
print("Class Order: PASSED")
print("Probability Verification: PASSED")


# ==========================================================
# 10. SAVE TRAINING SUMMARY
# ==========================================================

summary = pd.DataFrame([{

    "Model": "ResNet50 + SVM",

    "Kernel": "RBF",

    "C": best_c,

    "Gamma": best_gamma,

    "Training Images": len(X_train),

    "Validation Images": len(X_val),

    "Original Features": FEATURE_SIZE,

    "Selected Features": selected_features,

    "Removed Features": removed_features,

    "Support Vectors": len(svm.support_),

    "Training Accuracy":
        train_metrics["Accuracy"],

    "Validation Accuracy":
        validation_metrics["Accuracy"],

    "Validation Macro F1":
        validation_metrics["Macro F1"],

    "Accuracy Gap Percentage Points":
        accuracy_gap,

    "Tuning Time Seconds": tuning_time,

    "Training Time Seconds": training_time,

    "Model Size MB": model_size,

    "Probability Enabled": True,

    "Random Seed": SEED

}])

summary.to_csv(
    RESULTS_DIR / "Training Summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("SVM TRAINING SUMMARY")
print("=" * 70)

print(summary.T.to_string(header=False))

print("\nTesting Dataset Used: NO")
print("Models Directory:", MODELS_DIR)
print("Results Directory:", RESULTS_DIR)

print("\n" + "=" * 70)
print("SVM TRAINING: COMPLETED")
print("=" * 70)
