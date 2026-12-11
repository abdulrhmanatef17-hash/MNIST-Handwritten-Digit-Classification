
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from torchvision.datasets import MNIST

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR
    / "Results"
    / "Prediction Testing"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
SAMPLES_PER_CLASS = 10
CLASSES = list(range(10))


# ==========================================================
# IMPORT PREDICTION ENGINE
# ==========================================================

spec = importlib.util.spec_from_file_location(
    "prediction_engine",
    BASE_DIR / "Prediction Engine.py"
)

module = importlib.util.module_from_spec(spec)

spec.loader.exec_module(module)

PredictionEngine = module.PredictionEngine


# ==========================================================
# 1. LOAD MODELS
# ==========================================================

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("PREDICTION SYSTEM TESTING")
print("=" * 70)

engine = PredictionEngine()

engine.load_models()
engine.warmup()


# ==========================================================
# 2. LOAD TEST DATASET
# ==========================================================

print("\n2. LOADING TEST DATASET")
print("=" * 70)

dataset = MNIST(
    root=str(BASE_DIR / "Dataset"),
    train=False,
    download=False
)

labels = dataset.targets.numpy()

rng = np.random.default_rng(SEED)

selected_indices = []

for digit in CLASSES:

    available_indices = np.where(
        labels == digit
    )[0]

    selected = rng.choice(
        available_indices,
        size=SAMPLES_PER_CLASS,
        replace=False
    )

    selected_indices.extend(
        selected.tolist()
    )

assert len(selected_indices) == 100
assert len(set(selected_indices)) == 100

print("Selected Images:", len(selected_indices))
print("Images Per Class:", SAMPLES_PER_CLASS)
print("Sample Selection: PASSED")


# ==========================================================
# 3. TEST ALL MODELS
# ==========================================================

print("\n3. TESTING ALL MODELS")
print("=" * 70)

rows = []

for position, index in enumerate(
    selected_indices,
    start=1
):

    image, actual = dataset[index]

    predictions = engine.predict_mnist(
        image
    )

    predicted_digits = []

    for result in predictions:

        predicted = result["predicted_digit"]

        predicted_digits.append(predicted)

        probabilities = result["probabilities"]

        assert len(probabilities) == 10

        assert np.isclose(
            sum(probabilities.values()),
            1.0,
            atol=1e-8
        )

        row = {
            "Image Index": index,
            "Actual Digit": actual,
            "Model": result["model"],
            "Predicted Digit": predicted,
            "Confidence": result["confidence"],
            "Correct": predicted == actual,
            "Inference Time MS":
                result["inference_time_ms"]
        }

        for digit in CLASSES:

            row[f"Probability {digit}"] = (
                probabilities[digit]
            )

        rows.append(row)

    print(
        f"Image {position:03d}/100 | "
        f"Actual: {actual} | "
        f"SVM: {predicted_digits[0]} | "
        f"ResNet50: {predicted_digits[1]} | "
        f"VGG16: {predicted_digits[2]}"
    )

results = pd.DataFrame(rows)

assert len(results) == 300

results.to_csv(
    OUTPUT_DIR / "Prediction Results.csv",
    index=False
)

print("\nTotal Predictions:", len(results))
print("Probability Verification: PASSED")


# ==========================================================
# 4. PERFORMANCE SUMMARY
# ==========================================================

print("\n4. PERFORMANCE SUMMARY")
print("=" * 70)

summary_rows = []

for model_name in engine.model_names:

    model_results = results.loc[
        results["Model"] == model_name
    ]

    actual = model_results["Actual Digit"]
    predicted = model_results["Predicted Digit"]

    times = model_results["Inference Time MS"]

    accuracy = accuracy_score(
        actual,
        predicted
    )

    correct = int(
        model_results["Correct"].sum()
    )

    incorrect = len(model_results) - correct

    summary_rows.append({
        "Model": model_name,
        "Test Images": len(model_results),
        "Accuracy": accuracy,
        "Correct Predictions": correct,
        "Incorrect Predictions": incorrect,
        "Average Confidence":
            model_results["Confidence"].mean(),
        "Average Inference Time MS":
            times.mean(),
        "Median Inference Time MS":
            times.median(),
        "Minimum Inference Time MS":
            times.min(),
        "Maximum Inference Time MS":
            times.max(),
        "P95 Inference Time MS":
            np.percentile(times, 95)
    })

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================

    model_dir = OUTPUT_DIR / model_name

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cm = confusion_matrix(
        actual,
        predicted,
        labels=CLASSES
    )

    assert cm.sum() == 100
    assert np.trace(cm) == correct

    pd.DataFrame(
        cm,
        index=[
            f"Actual {i}"
            for i in CLASSES
        ],
        columns=[
            f"Predicted {i}"
            for i in CLASSES
        ]
    ).to_csv(
        model_dir / "Confusion Matrix.csv"
    )

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        f"{model_name}\nPrediction Testing"
    )

    fig.tight_layout()

    fig.savefig(
        model_dir / "Confusion Matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ======================================================
    # CLASSIFICATION REPORT
    # ======================================================

    report = classification_report(
        actual,
        predicted,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        model_dir / "Classification Report.csv"
    )

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_DIR / "Testing Summary.csv",
    index=False
)

display_summary = summary.copy()

display_summary["Accuracy"] *= 100
display_summary["Average Confidence"] *= 100

print(
    display_summary.round(4).to_string(
        index=False
    )
)


# ==========================================================
# 5. MODEL AGREEMENT
# ==========================================================

print("\n5. MODEL AGREEMENT")
print("=" * 70)

agreement = results.pivot(
    index="Image Index",
    columns="Model",
    values="Predicted Digit"
)

agreement["All Models Agree"] = (
    agreement.nunique(axis=1) == 1
)

actual_labels = results.groupby(
    "Image Index"
)["Actual Digit"].first()

agreement["Actual Digit"] = actual_labels

agreement.to_csv(
    OUTPUT_DIR / "Model Agreement.csv"
)

agreement_count = int(
    agreement["All Models Agree"].sum()
)

print("Total Images:", len(agreement))
print("All Models Agree:", agreement_count)

print(
    "Models Disagree:",
    len(agreement) - agreement_count
)


# ==========================================================
# 6. EXTERNAL IMAGE TESTING
# ==========================================================

print("\n6. EXTERNAL IMAGE TESTING")
print("=" * 70)

external_rows = []

for digit in CLASSES:

    index = next(
        index
        for index in selected_indices
        if labels[index] == digit
    )

    original, actual = dataset[index]

    # Simulate larger uploaded images.

    black_background = original.resize(
        (280, 280),
        Image.Resampling.BICUBIC
    ).convert("RGB")

    white_background = ImageOps.invert(
        black_background
    )

    black_result = engine.predict_image(
        black_background
    )

    white_result = engine.predict_image(
        white_background
    )

    black_tensor = (
        black_result["preprocessing"]["tensor"]
    )

    white_tensor = (
        white_result["preprocessing"]["tensor"]
    )

    import torch

    assert torch.allclose(
        black_tensor,
        white_tensor,
        atol=1e-6
    )

    for background, output in [
        ("Black", black_result),
        ("White", white_result)
    ]:

        for prediction in output["predictions"]:

            external_rows.append({
                "Actual Digit": actual,
                "Background": background,
                "Model": prediction["model"],
                "Predicted Digit":
                    prediction["predicted_digit"],
                "Confidence":
                    prediction["confidence"],
                "Correct": (
                    prediction["predicted_digit"]
                    == actual
                ),
                "Preprocessing Time MS":
                    output["preprocessing_time_ms"],
                "Inference Time MS":
                    prediction["inference_time_ms"]
            })

    print(
        f"Digit {digit} | "
        f"Black: {black_result['predicted_digits']} | "
        f"White: {white_result['predicted_digits']} | "
        f"Background Invariance: PASSED"
    )

external_results = pd.DataFrame(
    external_rows
)

assert len(external_results) == 60

external_results.to_csv(
    OUTPUT_DIR / "External Image Testing.csv",
    index=False
)

external_summary = (
    external_results.groupby(
        ["Model", "Background"]
    )["Correct"]
    .agg(["sum", "count", "mean"])
    .reset_index()
)

external_summary.columns = [
    "Model",
    "Background",
    "Correct",
    "Total",
    "Accuracy"
]

external_summary.to_csv(
    OUTPUT_DIR / "External Testing Summary.csv",
    index=False
)

print("\nExternal Image Results:")

print(
    external_summary.to_string(
        index=False
    )
)


# ==========================================================
# 7. INVALID INPUT TESTING
# ==========================================================

print("\n7. INVALID INPUT TESTING")
print("=" * 70)

invalid_images = {
    "Blank Black": Image.new(
        "RGB",
        (280, 280),
        "black"
    ),
    "Blank White": Image.new(
        "RGB",
        (280, 280),
        "white"
    ),
    "Blank Gray": Image.new(
        "RGB",
        (280, 280),
        "gray"
    )
}

for name, image in invalid_images.items():

    try:

        engine.predict_image(image)

    except ValueError as error:

        print(f"{name}: REJECTED")
        print(f"Reason: {error}")

    else:

        raise AssertionError(
            f"{name} was not rejected."
        )

print("Invalid Input Handling: PASSED")


# ==========================================================
# 8. SAVE INCORRECT PREDICTIONS
# ==========================================================

incorrect_results = results.loc[
    ~results["Correct"]
]

incorrect_results.to_csv(
    OUTPUT_DIR / "Incorrect Predictions.csv",
    index=False
)

external_incorrect = external_results.loc[
    ~external_results["Correct"]
]

external_incorrect.to_csv(
    OUTPUT_DIR / "External Incorrect Predictions.csv",
    index=False
)

print("\nIncorrect Predictions: SAVED")


# ==========================================================
# 9. FINAL VERIFICATION
# ==========================================================

print("\n9. FINAL VERIFICATION")
print("=" * 70)

print("Model Loading: PASSED")
print("100 MNIST Images: TESTED")
print("300 MNIST Predictions: COMPLETED")
print("60 External Predictions: COMPLETED")
print("Probability Verification: PASSED")
print("Background Invariance: PASSED")
print("Confusion Matrix Verification: PASSED")
print("Invalid Input Handling: PASSED")
print("Inference Time Measurement: PASSED")
print("Model Retraining: NOT PERFORMED")

print("\nResults Directory:", OUTPUT_DIR)

print("\n" + "=" * 70)
print("PREDICTION TESTING: COMPLETED")
print("=" * 70)
