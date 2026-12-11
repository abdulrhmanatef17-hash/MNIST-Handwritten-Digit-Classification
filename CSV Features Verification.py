
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

# Configuration
BASE_DIR = Path(__file__).resolve().parent
FEATURES_DIR = BASE_DIR / "Features" / "ResNet50"
SPLITS_DIR = BASE_DIR / "Dataset" / "Splits"
RESULTS_DIR = BASE_DIR / "Results" / "CSV Features Verification"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SIZE = 2048

EXPECTED_ROWS = {
    "Train": 50000,
    "Validation": 10000,
    "Test": 10000
}

FEATURE_COLUMNS = [
    f"Feature {i + 1}"
    for i in range(FEATURE_SIZE)
]

EXPECTED_COLUMNS = [
    "Image ID", *FEATURE_COLUMNS, "Label"
]

print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("CSV FEATURES VERIFICATION")
print("=" * 70)

summaries = []
all_ids = {}
all_hashes = {}

for split, expected_rows in EXPECTED_ROWS.items():

    print(f"\nVERIFYING {split.upper()} FEATURES")
    print("-" * 70)

    feature_file = FEATURES_DIR / f"{split} Features.csv"
    metadata_file = SPLITS_DIR / f"{split} Metadata.csv"

    dtype_map = {
        column: np.float32
        for column in FEATURE_COLUMNS
    }

    df = pd.read_csv(
        feature_file,
        dtype=dtype_map
    )

    metadata = pd.read_csv(metadata_file)

    assert df.columns.tolist() == EXPECTED_COLUMNS

    X = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    y = df["Label"].to_numpy()

    ids = df["Image ID"].tolist()

    # Dataset dimensions
    assert X.shape == (expected_rows, FEATURE_SIZE)

    # Missing and infinite values
    missing = int(df.isna().sum().sum())
    infinite = int(np.isinf(X).sum())

    # Duplicate IDs
    duplicate_ids = int(
        df["Image ID"].duplicated().sum()
    )

    # Feature statistics
    constant_features = int(
        (X.min(axis=0) == X.max(axis=0)).sum()
    )

    zero_vectors = int(
        np.all(X == 0, axis=1).sum()
    )

    # Metadata verification
    assert ids == metadata["Image ID"].tolist()

    assert np.array_equal(
        y,
        metadata["Label"].to_numpy()
    )

    assert np.isin(y, np.arange(10)).all()

    assert missing == 0
    assert infinite == 0
    assert duplicate_ids == 0
    assert zero_vectors == 0

    # Exact feature vector verification
    hashes = {
        hashlib.sha256(row.tobytes()).hexdigest()
        for row in X
    }

    duplicate_vectors = len(X) - len(hashes)

    all_ids[split] = set(ids)
    all_hashes[split] = hashes

    print("CSV Shape:", df.shape)
    print("Feature Shape:", X.shape)
    print("Missing Values:", missing)
    print("Infinite Values:", infinite)
    print("Duplicate Image IDs:", duplicate_ids)
    print("Duplicate Feature Vectors:", duplicate_vectors)
    print("Constant Features:", constant_features)
    print("Zero Feature Vectors:", zero_vectors)
    print("Minimum Feature:", X.min())
    print("Maximum Feature:", X.max())

    print("\nClass Distribution:")

    for label, count in enumerate(
        np.bincount(y, minlength=10)
    ):
        print(f"Class {label}: {count}")

    print("\nMetadata Verification: PASSED")
    print(f"{split} Features: PASSED")

    summaries.append({
        "Split": split,
        "Images": len(X),
        "Features": X.shape[1],
        "CSV Columns": df.shape[1],
        "Missing Values": missing,
        "Infinite Values": infinite,
        "Duplicate IDs": duplicate_ids,
        "Duplicate Vectors": duplicate_vectors,
        "Constant Features": constant_features,
        "Zero Vectors": zero_vectors
    })

    del df, X, y, metadata


# Cross-split verification
print("\n" + "=" * 70)
print("DATA LEAKAGE VERIFICATION")
print("=" * 70)

comparisons = [
    ("Train", "Validation"),
    ("Train", "Test"),
    ("Validation", "Test")
]

overlap_records = []

for first, second in comparisons:

    id_overlap = len(
        all_ids[first] & all_ids[second]
    )

    feature_overlap = len(
        all_hashes[first] & all_hashes[second]
    )

    print(f"\n{first} vs {second}")
    print("Image ID Overlap:", id_overlap)
    print("Exact Feature Overlap:", feature_overlap)

    assert id_overlap == 0

    overlap_records.append({
        "Comparison": f"{first} vs {second}",
        "Image ID Overlap": id_overlap,
        "Exact Feature Overlap": feature_overlap
    })


# Save reports
summary_df = pd.DataFrame(summaries)
overlap_df = pd.DataFrame(overlap_records)

summary_df.to_csv(
    RESULTS_DIR / "Verification Summary.csv",
    index=False
)

overlap_df.to_csv(
    RESULTS_DIR / "Overlap Verification.csv",
    index=False
)

print("\n" + "=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nTotal Images:", summary_df["Images"].sum())

print(
    "Total Feature Values:",
    summary_df["Images"].sum() * FEATURE_SIZE
)

print("\nResults Directory:", RESULTS_DIR)

print("\n" + "=" * 70)

if (
    overlap_df["Exact Feature Overlap"].sum() > 0
    or summary_df["Duplicate Vectors"].sum() > 0
):
    print("CSV FEATURES VERIFICATION: COMPLETED WITH WARNINGS")
else:
    print("CSV FEATURES VERIFICATION: PASSED")

print("=" * 70)
