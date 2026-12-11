
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import binomtest
from torchvision.datasets import MNIST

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

DATASET_DIR = BASE_DIR / "Dataset"
RESULTS_DIR = BASE_DIR / "Results"

OUTPUT_DIR = RESULTS_DIR / "Final Comparison"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CLASSES = list(range(10))
EXPECTED_TEST_SIZE = 10000

MODEL_NAMES = [
    "ResNet50 + SVM",
    "ResNet50 End to End",
    "VGG16 End to End"
]

MODEL_COLORS = [
    "#64748b",
    "#2563eb",
    "#16a34a"
]

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("FINAL MODEL COMPARISON")
print("=" * 70)


# ==========================================================
# 1. LOCATE MODEL RESULT DIRECTORIES
# ==========================================================

print("\n1. LOCATING MODEL RESULTS")
print("-" * 70)


def normalize_name(value):

    return "".join(
        character.lower()
        for character in str(value)
        if character.isalnum()
    )


def locate_evaluation_directory(keywords):

    candidates = []

    for folder in RESULTS_DIR.rglob("*"):

        if not folder.is_dir():
            continue

        name = normalize_name(folder.name)

        if all(
            keyword in name
            for keyword in keywords
        ):

            candidates.append(folder)

    if len(candidates) != 1:

        raise RuntimeError(
            f"Expected one evaluation directory "
            f"for {keywords}, found: {candidates}"
        )

    return candidates[0]


SVM_DIR = locate_evaluation_directory(
    ["svm", "evaluation"]
)

RESNET_DIR = locate_evaluation_directory(
    ["resnet50", "evaluation"]
)

VGG_DIR = locate_evaluation_directory(
    ["vgg16", "evaluation"]
)

MODEL_DIRECTORIES = {
    "ResNet50 + SVM": SVM_DIR,
    "ResNet50 End to End": RESNET_DIR,
    "VGG16 End to End": VGG_DIR
}

for name, directory in MODEL_DIRECTORIES.items():

    print(f"{name}: {directory}")

print("Result Directories: PASSED")


# ==========================================================
# 2. LOAD OFFICIAL MNIST TEST LABELS
# ==========================================================

print("\n2. LOADING OFFICIAL TEST LABELS")
print("-" * 70)

official_test = MNIST(
    root=str(DATASET_DIR),
    train=False,
    download=False
)

official_labels = (
    official_test.targets.numpy()
)

test_indices = np.load(
    DATASET_DIR
    / "Splits"
    / "Test Indices.npy"
)

assert len(official_labels) == EXPECTED_TEST_SIZE

assert len(test_indices) == EXPECTED_TEST_SIZE

assert np.array_equal(
    np.sort(test_indices),
    np.arange(EXPECTED_TEST_SIZE)
)

print("Official Test Images:", len(official_labels))
print("Test Indices Verification: PASSED")


# ==========================================================
# 3. LOAD PREDICTION FILES
# ==========================================================

print("\n3. LOADING PREDICTION FILES")
print("=" * 70)


def find_prediction_file(directory):

    preferred_names = [
        "Test Predictions.csv",
        "All Test Predictions.csv",
        "Predictions.csv",
        "Test Prediction Results.csv"
    ]

    for filename in preferred_names:

        path = directory / filename

        if path.exists():
            return path

    candidates = [

        path

        for path in directory.glob("*.csv")

        if "prediction" in path.name.lower()

        and "incorrect" not in path.name.lower()

        and "wrong" not in path.name.lower()
    ]

    if len(candidates) != 1:

        raise RuntimeError(
            f"Prediction file not uniquely found "
            f"in {directory}: {candidates}"
        )

    return candidates[0]


def find_column(df, alternatives, required=True):

    available = {

        normalize_name(column): column

        for column in df.columns
    }

    for alternative in alternatives:

        key = normalize_name(alternative)

        if key in available:

            return available[key]

    if required:

        raise ValueError(
            f"Required column missing: "
            f"{alternatives}\n"
            f"Available columns: "
            f"{df.columns.tolist()}"
        )

    return None


def parse_image_indices(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    if numeric.notna().all():

        values = numeric.to_numpy()

        if not np.all(
            values == np.floor(values)
        ):

            raise ValueError(
                "Image indices are not integers."
            )

        return values.astype(int)

    extracted = (

        series.astype(str)

        .str.extract(
            r"(\d+)(?:\.[A-Za-z]+)?$",
            expand=False
        )
    )

    if extracted.isna().any():

        raise ValueError(
            "Could not parse image IDs."
        )

    return extracted.astype(int).to_numpy()


def load_predictions(model_name, directory):

    path = find_prediction_file(directory)

    print(f"\nModel: {model_name}")
    print("Prediction File:", path.name)

    df = pd.read_csv(path)

    assert len(df) == EXPECTED_TEST_SIZE

    actual_column = find_column(

        df,

        [
            "Actual Label",
            "True Label",
            "Actual",
            "Ground Truth",
            "Label",
            "y_true"
        ]
    )

    predicted_column = find_column(

        df,

        [
            "Predicted Label",
            "Prediction",
            "Predicted",
            "Predicted Class",
            "y_pred"
        ]
    )

    index_column = find_column(

        df,

        [
            "Original Test Index",
            "Original Index",
            "Test Index",
            "Image Index",
            "Image ID",
            "ImageID",
            "Sample ID",
            "Index"
        ]
    )

    image_indices = parse_image_indices(
        df[index_column]
    )

    actual = pd.to_numeric(
        df[actual_column],
        errors="raise"
    ).to_numpy()

    predicted = pd.to_numeric(
        df[predicted_column],
        errors="raise"
    ).to_numpy()

    assert np.isin(actual, CLASSES).all()
    assert np.isin(predicted, CLASSES).all()

    actual = actual.astype(int)
    predicted = predicted.astype(int)

    assert len(
        np.unique(image_indices)
    ) == EXPECTED_TEST_SIZE

    assert np.array_equal(

        np.sort(image_indices),

        np.arange(EXPECTED_TEST_SIZE)
    )

    # Sort all predictions by original test index.

    order = np.argsort(image_indices)

    image_indices = image_indices[order]

    actual = actual[order]
    predicted = predicted[order]

    # Verify against official MNIST labels.

    assert np.array_equal(

        actual,

        official_labels[image_indices]

    ), (
        f"Official label alignment failed "
        f"for {model_name}"
    )

    probability_columns = []

    for digit in CLASSES:

        column = find_column(

            df,

            [
                f"Probability {digit}",
                f"Prob {digit}",
                f"Class {digit} Probability",
                f"Probability Class {digit}",
                f"Prob Class {digit}",
                f"Class {digit}"
            ],

            required=False
        )

        probability_columns.append(column)

    probabilities = None

    if all(
        column is not None
        for column in probability_columns
    ):

        probabilities = df[
            probability_columns
        ].to_numpy(dtype=float)[order]

        assert probabilities.shape == (
            EXPECTED_TEST_SIZE,
            10
        )

        assert np.isfinite(
            probabilities
        ).all()

        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

        assert np.allclose(

            probabilities.sum(axis=1),

            1.0,

            atol=1e-5
        )

        agreement = np.mean(

            probabilities.argmax(axis=1)

            == predicted
        )

        print(
            "Probability Prediction Agreement:",
            f"{agreement * 100:.4f}%"
        )

        # SVC predict() and predict_proba()
        # may legitimately disagree.

        if model_name != "ResNet50 + SVM":

            assert np.array_equal(

                probabilities.argmax(axis=1),

                predicted
            )

        print("Probability Verification: PASSED")

    else:

        print(
            "WARNING: Complete probability "
            "columns were not found."
        )

    print("Test Images:", len(actual))
    print("Unique Image Indices: PASSED")
    print("Official Label Alignment: PASSED")

    return {

        "indices": image_indices,

        "actual": actual,

        "predicted": predicted,

        "probabilities": probabilities,

        "path": path
    }


predictions = {}

for model_name in MODEL_NAMES:

    predictions[model_name] = load_predictions(

        model_name,

        MODEL_DIRECTORIES[model_name]
    )


# ==========================================================
# 4. CROSS-MODEL DATASET VERIFICATION
# ==========================================================

print("\n4. CROSS-MODEL DATASET VERIFICATION")
print("=" * 70)

reference = predictions[MODEL_NAMES[0]]

for model_name in MODEL_NAMES[1:]:

    current = predictions[model_name]

    assert np.array_equal(

        reference["indices"],

        current["indices"]
    )

    assert np.array_equal(

        reference["actual"],

        current["actual"]
    )

print("Same Test Images: PASSED")
print("Same Ground Truth Labels: PASSED")
print("Same Sample Ordering: PASSED")
print("Cross-Model Dataset Verification: PASSED")


# ==========================================================
# 5. LOAD EXISTING SUMMARY INFORMATION
# ==========================================================

def load_summary(directory):

    preferred = [

        directory / "Evaluation Summary.csv",

        directory / "Test Summary.csv",

        directory / "SVM Evaluation Summary.csv"
    ]

    for path in preferred:

        if path.exists():

            df = pd.read_csv(path)

            if len(df) == 1:

                return df.iloc[0].to_dict()

    candidates = list(
        directory.glob("*Summary*.csv")
    )

    if len(candidates) == 1:

        df = pd.read_csv(candidates[0])

        if len(df) == 1:

            return df.iloc[0].to_dict()

    return {}


def get_value(summary, alternatives):

    normalized = {

        normalize_name(key): value

        for key, value in summary.items()
    }

    for alternative in alternatives:

        key = normalize_name(alternative)

        if key in normalized:

            try:

                value = float(normalized[key])

                if np.isfinite(value):

                    return value

            except (TypeError, ValueError):

                continue

    return np.nan


def get_accuracy(summary, alternatives):

    value = get_value(
        summary,
        alternatives
    )

    if np.isfinite(value) and value > 1:

        value /= 100

    return value


def find_training_summary(model_name):

    if model_name == "ResNet50 + SVM":

        keywords = ["svm", "training"]

    elif model_name == "ResNet50 End to End":

        keywords = ["resnet50", "training"]

    else:

        keywords = ["vgg16", "training"]

    candidates = []

    for path in RESULTS_DIR.rglob("*.csv"):

        folder_name = normalize_name(
            path.parent.name
        )

        if not all(

            keyword in folder_name

            for keyword in keywords
        ):

            continue

        if "summary" not in path.name.lower():

            continue

        candidates.append(path)

    if len(candidates) == 1:

        df = pd.read_csv(candidates[0])

        if len(df) == 1:

            return df.iloc[0].to_dict()

    return {}


# ==========================================================
# 6. RECOMPUTE ALL CLASSIFICATION METRICS
# ==========================================================

print("\n6. RECOMPUTING MODEL METRICS")
print("=" * 70)

comparison_rows = []
class_rows = []
verification_rows = []

for model_name in MODEL_NAMES:

    data = predictions[model_name]

    y_true = data["actual"]
    y_pred = data["predicted"]
    y_prob = data["probabilities"]

    directory = MODEL_DIRECTORIES[
        model_name
    ]

    model_output = OUTPUT_DIR / model_name

    model_output.mkdir(
        parents=True,
        exist_ok=True
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(

        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    recall = recall_score(

        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(

        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(

        y_true,
        y_pred,
        labels=CLASSES,
        average="weighted",
        zero_division=0
    )

    correct = int(
        np.sum(y_true == y_pred)
    )

    incorrect = int(
        np.sum(y_true != y_pred)
    )

    probability_loss = np.nan

    if y_prob is not None:

        probability_loss = log_loss(

            y_true,

            y_prob,

            labels=CLASSES
        )

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=CLASSES
    )

    assert cm.sum() == EXPECTED_TEST_SIZE

    assert np.trace(cm) == correct

    assert cm.sum() - np.trace(cm) == incorrect

    assert np.isclose(

        np.trace(cm) / cm.sum(),

        accuracy
    )

    report = classification_report(

        y_true,

        y_pred,

        labels=CLASSES,

        output_dict=True,

        zero_division=0
    )

    assert np.isclose(

        report["macro avg"]["precision"],

        precision
    )

    assert np.isclose(

        report["macro avg"]["recall"],

        recall
    )

    assert np.isclose(

        report["macro avg"]["f1-score"],

        macro_f1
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

    cm_df.to_csv(

        model_output / "Confusion Matrix.csv"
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

        values_format="d"
    )

    ax.set_title(

        f"{model_name}\n"
        f"MNIST Test Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(

        model_output / "Confusion Matrix.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    pd.DataFrame(report).T.to_csv(

        model_output / "Classification Report.csv"
    )

    report_text = classification_report(

        y_true,

        y_pred,

        labels=CLASSES,

        digits=6,

        zero_division=0
    )

    (
        model_output
        / "Classification Report.txt"

    ).write_text(

        report_text,

        encoding="utf-8"
    )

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

        assert tp + fp + tn + fn == 10000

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

        assert np.isclose(

            class_precision,

            report[str(digit)]["precision"]
        )

        assert np.isclose(

            class_recall,

            report[str(digit)]["recall"]
        )

        assert np.isclose(

            class_f1,

            report[str(digit)]["f1-score"]
        )

        class_rows.append({

            "Model": model_name,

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

    evaluation_summary = load_summary(
        directory
    )

    training_summary = find_training_summary(
        model_name
    )

    combined_summary = {

        **training_summary,

        **evaluation_summary
    }

    train_accuracy = get_accuracy(

        combined_summary,

        ["Training Accuracy", "Train Accuracy"]
    )

    val_accuracy = get_accuracy(

        combined_summary,

        ["Validation Accuracy", "Val Accuracy"]
    )

    reported_accuracy = get_accuracy(

        evaluation_summary,

        ["Accuracy", "Test Accuracy"]
    )

    training_time = get_value(

        combined_summary,

        [
            "Training Time Seconds",
            "Total Training Time Seconds",
            "Training Time"
        ]
    )

    inference_time = get_value(

        evaluation_summary,

        [
            "Inference Time Seconds",
            "Testing Time Seconds",
            "Prediction Time Seconds"
        ]
    )

    model_size = get_value(

        evaluation_summary,

        ["Model Size MB", "Model Size MiB"]
    )

    parameters = get_value(

        combined_summary,

        ["Total Parameters"]
    )

    best_epoch = get_value(

        combined_summary,

        ["Best Epoch"]
    )

    if np.isnan(reported_accuracy):

        accuracy_status = "NOT AVAILABLE"

    elif np.isclose(

        reported_accuracy,

        accuracy,

        atol=1e-8,

        rtol=0
    ):

        accuracy_status = "MATCH"

    else:

        accuracy_status = "MISMATCH"

    verification_rows.append({

        "Model": model_name,

        "Test Samples": len(y_true),

        "Official Label Alignment": "PASSED",

        "Confusion Matrix": "PASSED",

        "Per Class Metrics": "PASSED",

        "Probability Availability": (
            "AVAILABLE"
            if y_prob is not None
            else "MISSING"
        ),

        "Reported Accuracy":
            reported_accuracy,

        "Recomputed Accuracy":
            accuracy,

        "Accuracy Agreement":
            accuracy_status
    })

    # Compare all available reported metrics
    # with independently recomputed values.

    reported_metrics = {

        "Accuracy": accuracy,

        "Macro Precision": precision,

        "Macro Recall": recall,

        "Macro F1": macro_f1,

        "Weighted F1": weighted_f1,

        "Log Loss": probability_loss,

        "Correct Predictions": correct,

        "Incorrect Predictions": incorrect
    }

    metric_audit = []

    for metric, recomputed in reported_metrics.items():

        old_value = get_value(

            evaluation_summary,

            [metric]
        )

        if metric in [

            "Accuracy",

            "Macro Precision",

            "Macro Recall",

            "Macro F1",

            "Weighted F1"

        ] and np.isfinite(old_value):

            if old_value > 1:

                old_value /= 100

        if (

            not np.isfinite(old_value)

            or not np.isfinite(recomputed)
        ):

            status = "NOT AVAILABLE"

        elif np.isclose(

            old_value,

            recomputed,

            atol=1e-6,

            rtol=0
        ):

            status = "MATCH"

        else:

            status = "MISMATCH"

        metric_audit.append({

            "Metric": metric,

            "Reported": old_value,

            "Recomputed": recomputed,

            "Status": status
        })

    audit_df = pd.DataFrame(metric_audit)

    audit_df.to_csv(

        model_output / "Metrics Audit.csv",

        index=False
    )

    comparison_rows.append({

        "Model": model_name,

        "Training Accuracy": train_accuracy,

        "Validation Accuracy": val_accuracy,

        "Test Accuracy": accuracy,

        "Macro Precision": precision,

        "Macro Recall": recall,

        "Macro F1": macro_f1,

        "Weighted F1": weighted_f1,

        "Log Loss": probability_loss,

        "Correct Predictions": correct,

        "Incorrect Predictions": incorrect,

        "Error Rate": 1 - accuracy,

        "Train Test Gap PP":
            (train_accuracy - accuracy) * 100,

        "Validation Test Gap PP":
            (val_accuracy - accuracy) * 100,

        "Training Time Seconds": training_time,

        "Training Time Minutes":
            training_time / 60,

        "Inference Time Seconds": inference_time,

        "Average Inference Time MS":
            inference_time / len(y_true) * 1000,

        "Model Size MB": model_size,

        "Total Parameters": parameters,

        "Best Epoch": best_epoch,

        "Metrics Verification": "PASSED"
    })

    print("\nModel:", model_name)

    print(
        f"Recomputed Accuracy: "
        f"{accuracy * 100:.4f}%"
    )

    print(
        f"Macro Precision: {precision:.6f}"
    )

    print(
        f"Macro Recall: {recall:.6f}"
    )

    print(
        f"Macro F1: {macro_f1:.6f}"
    )

    print("Correct Predictions:", correct)
    print("Incorrect Predictions:", incorrect)

    print("Reported Accuracy:", accuracy_status)

    print("\nMetrics Audit:")

    print(
        audit_df.round(6).to_string(
            index=False
        )
    )

    print("Recomputed Metrics: PASSED")


# ==========================================================
# 7. FINAL COMPARISON TABLE
# ==========================================================

print("\n7. FINAL COMPARISON TABLE")
print("=" * 70)

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df["Accuracy Rank"] = (

    comparison_df["Test Accuracy"]

    .rank(
        method="min",
        ascending=False
    )

    .astype(int)
)

comparison_df.to_csv(

    OUTPUT_DIR / "Final Comparison.csv",

    index=False
)

class_df = pd.DataFrame(class_rows)

class_df.to_csv(

    OUTPUT_DIR / "Per Class Comparison.csv",

    index=False
)

verification_df = pd.DataFrame(
    verification_rows
)

verification_df.to_csv(

    OUTPUT_DIR / "Verification Report.csv",

    index=False
)

display_df = comparison_df.copy()

percentage_columns = [

    "Training Accuracy",

    "Validation Accuracy",

    "Test Accuracy",

    "Macro Precision",

    "Macro Recall",

    "Macro F1",

    "Weighted F1",

    "Error Rate"
]

for column in percentage_columns:

    display_df[column] *= 100

print(

    display_df[

        [

            "Model",

            "Test Accuracy",

            "Macro Precision",

            "Macro Recall",

            "Macro F1",

            "Correct Predictions",

            "Incorrect Predictions",

            "Accuracy Rank"
        ]

    ].round(4).to_string(index=False)
)


# ==========================================================
# 8. GENERALIZATION COMPARISON
# ==========================================================

print("\n8. GENERALIZATION COMPARISON")
print("=" * 70)

generalization_df = display_df[

    [

        "Model",

        "Training Accuracy",

        "Validation Accuracy",

        "Test Accuracy",

        "Train Test Gap PP",

        "Validation Test Gap PP"
    ]
]

print(

    generalization_df.round(4).to_string(
        index=False
    )
)

generalization_df.to_csv(

    OUTPUT_DIR / "Generalization Comparison.csv",

    index=False
)


# ==========================================================
# 9. COMPUTATIONAL EFFICIENCY
# ==========================================================

print("\n9. COMPUTATIONAL EFFICIENCY")
print("=" * 70)

efficiency_df = comparison_df[

    [

        "Model",

        "Training Time Seconds",

        "Training Time Minutes",

        "Inference Time Seconds",

        "Average Inference Time MS",

        "Model Size MB",

        "Total Parameters"
    ]
]

print(

    efficiency_df.round(4).to_string(
        index=False
    )
)

efficiency_df.to_csv(

    OUTPUT_DIR / "Efficiency Comparison.csv",

    index=False
)

print(
    "\nNOTE: SVM training time may exclude "
    "feature extraction."
)

print(
    "SVM inference time may exclude "
    "ResNet50 feature extraction."
)

print(
    "SVM model size may exclude "
    "the ResNet50 feature extractor."
)

print(
    "Missing metadata is represented by NaN."
)


# ==========================================================
# 10. STATISTICAL COMPARISON - MCNEMAR TEST
# ==========================================================

print("\n10. STATISTICAL COMPARISON")
print("=" * 70)

statistical_rows = []

number_of_tests = 3

alpha = 0.05

adjusted_alpha = alpha / number_of_tests

for model_a, model_b in combinations(

    MODEL_NAMES,

    2
):

    a = predictions[model_a]

    b = predictions[model_b]

    correct_a = (

        a["actual"] == a["predicted"]
    )

    correct_b = (

        b["actual"] == b["predicted"]
    )

    both_correct = int(

        np.sum(correct_a & correct_b)
    )

    a_correct_b_wrong = int(

        np.sum(correct_a & ~correct_b)
    )

    a_wrong_b_correct = int(

        np.sum(~correct_a & correct_b)
    )

    both_wrong = int(

        np.sum(~correct_a & ~correct_b)
    )

    discordant = (

        a_correct_b_wrong

        + a_wrong_b_correct
    )

    if discordant == 0:

        p_value = 1.0

    else:

        p_value = binomtest(

            k=a_correct_b_wrong,

            n=discordant,

            p=0.5,

            alternative="two-sided"

        ).pvalue

    adjusted_p = min(

        p_value * number_of_tests,

        1.0
    )

    significant = (

        p_value < adjusted_alpha
    )

    statistical_rows.append({

        "Model A": model_a,

        "Model B": model_b,

        "Both Correct": both_correct,

        "A Correct B Wrong":
            a_correct_b_wrong,

        "A Wrong B Correct":
            a_wrong_b_correct,

        "Both Wrong": both_wrong,

        "Discordant Samples": discordant,

        "P Value": p_value,

        "Adjusted P Value": adjusted_p,

        "Significant Difference":
            significant
    })

    print(f"\n{model_a} vs {model_b}")

    print("Both Correct:", both_correct)

    print(
        "A Correct / B Wrong:",
        a_correct_b_wrong
    )

    print(
        "A Wrong / B Correct:",
        a_wrong_b_correct
    )

    print("Both Wrong:", both_wrong)

    print(f"P Value: {p_value:.8f}")

    print(
        f"Adjusted P Value: {adjusted_p:.8f}"
    )

    print(
        "Statistically Significant:",
        significant
    )

statistical_df = pd.DataFrame(
    statistical_rows
)

statistical_df.to_csv(

    OUTPUT_DIR / "Statistical Comparison.csv",

    index=False
)

print("\nTest: Exact McNemar Test")
print("Multiple Comparison: Bonferroni")
print("Original Alpha:", alpha)
print("Adjusted Alpha:", adjusted_alpha)


# ==========================================================
# 11. PREDICTION AGREEMENT
# ==========================================================

print("\n11. PREDICTION AGREEMENT")
print("=" * 70)

agreement_df = pd.DataFrame({

    "Original Test Index":
        reference["indices"],

    "Actual Label":
        reference["actual"]
})

correctness_columns = []

for model_name in MODEL_NAMES:

    data = predictions[model_name]

    agreement_df[

        f"{model_name} Prediction"

    ] = data["predicted"]

    column = f"{model_name} Correct"

    agreement_df[column] = (

        data["actual"] == data["predicted"]
    )

    correctness_columns.append(column)

agreement_df["Correct Model Count"] = (

    agreement_df[correctness_columns]

    .sum(axis=1)
)

all_correct = int(

    (
        agreement_df["Correct Model Count"]
        == 3
    ).sum()
)

all_wrong = int(

    (
        agreement_df["Correct Model Count"]
        == 0
    ).sum()
)

at_least_one_correct = (

    EXPECTED_TEST_SIZE - all_wrong
)

agreement_df.to_csv(

    OUTPUT_DIR / "Prediction Agreement.csv",

    index=False
)

agreement_df.loc[

    agreement_df["Correct Model Count"] == 0

].to_csv(

    OUTPUT_DIR / "Common Incorrect Predictions.csv",

    index=False
)

print("All Models Correct:", all_correct)
print("All Models Wrong:", all_wrong)

print(

    "At Least One Model Correct:",

    at_least_one_correct
)


# ==========================================================
# 12. COMPARISON CHARTS
# ==========================================================

print("\n12. GENERATING COMPARISON CHARTS")
print("=" * 70)


def save_bar_chart(

        column,

        title,

        ylabel,

        filename,

        multiplier=1,

        percentage=False
):

    data = comparison_df.dropna(
        subset=[column]
    )

    if data.empty:

        print(f"Skipped: {filename}")

        return

    values = (

        data[column].to_numpy()

        * multiplier
    )

    colors = [

        MODEL_COLORS[
            MODEL_NAMES.index(name)
        ]

        for name in data["Model"]
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(

        data["Model"],

        values,

        color=colors,

        width=0.55
    )

    ax.set_title(

        title,

        fontsize=15,

        fontweight="bold"
    )

    ax.set_ylabel(ylabel)

    ax.grid(

        axis="y",

        alpha=0.2
    )

    if percentage:

        ax.set_ylim(0, 105)

    else:

        ax.set_ylim(

            0,

            max(values.max() * 1.18, 0.001)
        )

    for bar, value in zip(bars, values):

        suffix = "%" if percentage else ""

        ax.annotate(

            f"{value:.2f}{suffix}",

            xy=(

                bar.get_x()
                + bar.get_width() / 2,

                bar.get_height()
            ),

            xytext=(0, 5),

            textcoords="offset points",

            ha="center",

            fontweight="bold"
        )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


save_bar_chart(

    "Test Accuracy",

    "MNIST Test Accuracy Comparison",

    "Accuracy (%)",

    "Accuracy Comparison.png",

    multiplier=100,

    percentage=True
)

save_bar_chart(

    "Macro F1",

    "Macro F1 Score Comparison",

    "Macro F1 (%)",

    "F1 Score Comparison.png",

    multiplier=100,

    percentage=True
)

save_bar_chart(

    "Incorrect Predictions",

    "Classification Error Comparison",

    "Incorrect Predictions",

    "Error Comparison.png"
)

save_bar_chart(

    "Training Time Minutes",

    "Reported Training Time Comparison",

    "Time (Minutes)",

    "Training Time Comparison.png"
)

save_bar_chart(

    "Inference Time Seconds",

    "Reported Inference Time Comparison",

    "Time (Seconds)",

    "Inference Time Comparison.png"
)

save_bar_chart(

    "Model Size MB",

    "Reported Model Size Comparison",

    "Model Size (MiB)",

    "Model Size Comparison.png"
)


# ==========================================================
# 13. PER CLASS F1 COMPARISON
# ==========================================================

fig, ax = plt.subplots(
    figsize=(13, 6)
)

positions = np.arange(10)

width = 0.25

for i, model_name in enumerate(MODEL_NAMES):

    data = class_df.loc[

        class_df["Model"] == model_name

    ].sort_values("Class")

    ax.bar(

        positions + (i - 1) * width,

        data["F1 Score"] * 100,

        width=width,

        label=model_name,

        color=MODEL_COLORS[i]
    )

ax.set_xticks(positions)

ax.set_xlabel("Digit Class")

ax.set_ylabel("F1 Score (%)")

ax.set_title("Per Class F1 Score Comparison")

ax.set_ylim(0, 105)

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(

    OUTPUT_DIR / "Per Class F1 Comparison.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)

print("Saved: Per Class F1 Comparison.png")


# ==========================================================
# 14. IDENTIFY BEST PERFORMING MODELS
# ==========================================================

print("\n14. BEST PERFORMING MODELS")
print("=" * 70)

criteria = [

    ("Test Accuracy", "max"),

    ("Macro Precision", "max"),

    ("Macro Recall", "max"),

    ("Macro F1", "max"),

    ("Log Loss", "min"),

    ("Incorrect Predictions", "min")
]

best_rows = []

for metric, direction in criteria:

    available = comparison_df.dropna(
        subset=[metric]
    )

    if available.empty:
        continue

    if direction == "max":

        best_value = available[metric].max()

    else:

        best_value = available[metric].min()

    winners = available.loc[

        np.isclose(

            available[metric],

            best_value,

            atol=1e-12,

            rtol=0
        )
    ]

    winner_names = ", ".join(
        winners["Model"]
    )

    best_rows.append({

        "Criterion": metric,

        "Best Model": winner_names,

        "Value": best_value
    })

    print(f"{metric}: {winner_names}")

    print(f"Value: {best_value:.6f}")

best_df = pd.DataFrame(best_rows)

best_df.to_csv(

    OUTPUT_DIR / "Best Models.csv",

    index=False
)


# ==========================================================
# 15. FINAL VERIFICATION SUMMARY
# ==========================================================

print("\n15. FINAL VERIFICATION SUMMARY")
print("=" * 70)

print(

    verification_df.to_string(
        index=False
    )
)

print("\nClassification Metrics: RECOMPUTED")
print("Official Test Labels: VERIFIED")
print("Same Test Dataset: VERIFIED")
print("Confusion Matrices: VERIFIED")
print("Per Class Metrics: VERIFIED")
print("Statistical Comparison: COMPLETED")
print("Model Retraining: NOT PERFORMED")

print(
    "\nNOTE: Test ranking is descriptive. "
    "It must not be used to tune the models "
    "or claim an unbiased post-selection result."
)

print("\nResults Directory:", OUTPUT_DIR)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON: COMPLETED")
print("=" * 70)
