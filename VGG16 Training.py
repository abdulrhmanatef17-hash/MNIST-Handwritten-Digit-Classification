
from pathlib import Path
import time
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from torchvision.datasets import MNIST
from torchvision import transforms
from torchvision.models import vgg16, VGG16_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from tqdm import tqdm


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "Dataset"
SPLITS_DIR = DATASET_DIR / "Splits"

MODELS_DIR = (
    BASE_DIR / "Models" / "Approach 2" / "VGG16"
)

RESULTS_DIR = (
    BASE_DIR / "Results" / "VGG16 Training"
)

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

IMAGE_SIZE = 64
NUM_CLASSES = 10

BATCH_SIZE = 128
MAX_EPOCHS = 15

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

DROPOUT = 0.3

EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 0.0001

NUM_WORKERS = 0

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

BEST_MODEL_PATH = MODELS_DIR / "Best VGG16.pth"
LAST_MODEL_PATH = MODELS_DIR / "Last VGG16.pth"


# ==========================================================
# 1. RANDOM SEED AND DEVICE
# ==========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():

    DEVICE = torch.device("mps")

elif torch.cuda.is_available():

    DEVICE = torch.device("cuda")

else:

    DEVICE = torch.device("cpu")


def synchronize_device():

    if DEVICE.type == "mps":

        torch.mps.synchronize()

    elif DEVICE.type == "cuda":

        torch.cuda.synchronize()


print("=" * 70)
print("MNIST CLASSIFICATION AI")
print("APPROACH 2 - VGG16 END TO END TRAINING")
print("=" * 70)

print("\n1. TRAINING CONFIGURATION")
print("-" * 70)

print("Device:", DEVICE)
print("Random Seed:", SEED)
print("Image Size:", IMAGE_SIZE)
print("Batch Size:", BATCH_SIZE)
print("Maximum Epochs:", MAX_EPOCHS)
print("Learning Rate:", LEARNING_RATE)
print("Weight Decay:", WEIGHT_DECAY)
print("Dropout:", DROPOUT)
print("Early Stopping Patience:",
      EARLY_STOPPING_PATIENCE)


# ==========================================================
# 2. IMAGE TRANSFORMATIONS
# ==========================================================

print("\n2. IMAGE TRANSFORMATIONS")
print("-" * 70)

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomAffine(
        degrees=10,
        translate=(0.08, 0.08),
        scale=(0.90, 1.10),
        interpolation=transforms.InterpolationMode.BILINEAR,
        fill=0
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


validation_transform = transforms.Compose([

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

print("Training Augmentation: ENABLED")
print("Validation Augmentation: DISABLED")
print("ImageNet Normalization: ENABLED")
print("Horizontal Flip: DISABLED")
print("Vertical Flip: DISABLED")


# ==========================================================
# 3. LOAD EXISTING DATASET SPLITS
# ==========================================================

print("\n3. LOADING EXISTING DATASET SPLITS")
print("-" * 70)

train_indices = np.load(
    SPLITS_DIR / "Train Indices.npy"
)

validation_indices = np.load(
    SPLITS_DIR / "Validation Indices.npy"
)

assert len(train_indices) == 50000
assert len(validation_indices) == 10000

assert len(np.unique(train_indices)) == 50000
assert len(np.unique(validation_indices)) == 10000

assert len(
    np.intersect1d(
        train_indices,
        validation_indices
    )
) == 0

assert np.array_equal(
    np.sort(
        np.concatenate([
            train_indices,
            validation_indices
        ])
    ),
    np.arange(60000)
)

original_train = MNIST(
    root=str(DATASET_DIR),
    train=True,
    download=False,
    transform=train_transform
)

original_validation = MNIST(
    root=str(DATASET_DIR),
    train=True,
    download=False,
    transform=validation_transform
)

train_dataset = Subset(
    original_train,
    train_indices.tolist()
)

validation_dataset = Subset(
    original_validation,
    validation_indices.tolist()
)

clean_train_dataset = Subset(
    original_validation,
    train_indices.tolist()
)

print("Training Images:", len(train_dataset))
print("Validation Images:", len(validation_dataset))
print("Training Validation Overlap: 0")
print("Test Dataset: NOT LOADED")
print("Dataset Split Verification: PASSED")


# ==========================================================
# 4. CREATE DATA LOADERS
# ==========================================================

print("\n4. CREATING DATA LOADERS")
print("-" * 70)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,
    generator=generator
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

clean_train_loader = DataLoader(
    clean_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

print("Training Batches:", len(train_loader))
print("Validation Batches:", len(validation_loader))

sample_images, sample_labels = next(
    iter(train_loader)
)

assert sample_images.shape[1:] == (
    3, IMAGE_SIZE, IMAGE_SIZE
)

print("Input Batch Shape:", sample_images.shape)
print("Label Batch Shape:", sample_labels.shape)
print("Data Loader Verification: PASSED")


# ==========================================================
# 5. LOAD PRE-TRAINED VGG16
# ==========================================================

print("\n5. LOADING PRE-TRAINED VGG16")
print("-" * 70)

model = vgg16(
    weights=VGG16_Weights.IMAGENET1K_V1
)

original_parameters = sum(
    p.numel()
    for p in model.parameters()
)

# Replace original pooling layer
# with Global Average Pooling.

model.avgpool = nn.AdaptiveAvgPool2d(
    (1, 1)
)

# Replace the original large classifier.

model.classifier = nn.Sequential(

    nn.Dropout(p=DROPOUT),

    nn.Linear(
        512,
        NUM_CLASSES
    )
)

# Full fine-tuning.

for parameter in model.parameters():

    parameter.requires_grad = True

model = model.to(DEVICE)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

parameter_reduction = (
    1 - total_parameters / original_parameters
) * 100

print("Model: Modified VGG16")
print("Weights: ImageNet V1")
print("Original Parameters:", original_parameters)
print("Total Parameters:", total_parameters)
print("Trainable Parameters:", trainable_parameters)

print(
    "Frozen Parameters:",
    total_parameters - trainable_parameters
)

print(
    f"Parameter Reduction: "
    f"{parameter_reduction:.2f}%"
)

print("Backbone: TRAINABLE")
print("Pooling: Global Average Pooling")
print("Classifier Input Features: 512")
print("Classifier Output Classes:", NUM_CLASSES)

model.eval()

with torch.inference_mode():

    sample_output = model(
        sample_images[:8].to(DEVICE)
    )

assert sample_output.shape == (8, 10)

print("Output Shape:", sample_output.shape)
print("Model Verification: PASSED")


# ==========================================================
# 6. LOSS, OPTIMIZER AND SCHEDULER
# ==========================================================

print("\n6. LOSS AND OPTIMIZER")
print("-" * 70)

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
    min_lr=0.000001
)

print("Loss Function: CrossEntropyLoss")
print("Optimizer: AdamW")
print("Scheduler: ReduceLROnPlateau")
print("Softmax During Training: DISABLED")


# ==========================================================
# 7. METRICS FUNCTION
# ==========================================================

def calculate_metrics(labels, predictions):

    return {

        "Accuracy": accuracy_score(
            labels,
            predictions
        ),

        "Precision": precision_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    }


# ==========================================================
# 8. TRAINING FUNCTION
# ==========================================================

def train_one_epoch(epoch):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch} Training",
        unit="batch"
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite training loss detected"
            )

        loss.backward()

        optimizer.step()

        predictions = outputs.argmax(
            dim=1
        )

        batch_size = labels.size(0)

        running_loss += (
            loss.item() * batch_size
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        progress.set_postfix({

            "Loss":
                f"{running_loss / total:.4f}",

            "Accuracy":
                f"{100 * correct / total:.2f}%"
        })

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["Loss"] = running_loss / total

    return metrics


# ==========================================================
# 9. EVALUATION FUNCTION
# ==========================================================

def evaluate_loader(loader, description):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    progress = tqdm(
        loader,
        desc=description,
        unit="batch"
    )

    with torch.inference_mode():

        for images, labels in progress:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite evaluation loss detected"
                )

            predictions = outputs.argmax(
                dim=1
            )

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            progress.set_postfix({

                "Loss":
                    f"{running_loss / total:.4f}",

                "Accuracy":
                    f"{100 * correct / total:.2f}%"
            })

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    metrics["Loss"] = running_loss / total

    return metrics


# ==========================================================
# 10. CHECKPOINT FUNCTION
# ==========================================================

def save_checkpoint(
        path,
        epoch,
        train_metrics,
        validation_metrics
):

    checkpoint = {

        "architecture": "Modified VGG16",

        "epoch": epoch,

        "model_state_dict": {

            key: value.detach().cpu()

            for key, value
            in model.state_dict().items()
        },

        "num_classes": NUM_CLASSES,

        "image_size": IMAGE_SIZE,

        "dropout": DROPOUT,

        "mean": MEAN,

        "std": STD,

        "pooling": "Global Average Pooling",

        "classifier_input_features": 512,

        "class_names": list(range(10)),

        "training_metrics": train_metrics,

        "validation_metrics": validation_metrics,

        "random_seed": SEED
    }

    torch.save(
        checkpoint,
        path
    )


# ==========================================================
# 11. MAIN TRAINING LOOP
# ==========================================================

print("\n" + "=" * 70)
print("STARTING VGG16 TRAINING")
print("=" * 70)

history = []

best_validation_loss = float("inf")

early_stopping_reference = float("inf")

best_epoch = 0

epochs_without_improvement = 0

early_stopped = False

synchronize_device()

training_start = time.perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):

    print("\n" + "=" * 70)

    print(
        f"EPOCH {epoch}/{MAX_EPOCHS}"
    )

    print("=" * 70)

    synchronize_device()

    epoch_start = time.perf_counter()

    current_lr = optimizer.param_groups[0]["lr"]

    train_metrics = train_one_epoch(
        epoch
    )

    validation_metrics = evaluate_loader(

        validation_loader,

        f"Epoch {epoch} Validation"
    )

    scheduler.step(
        validation_metrics["Loss"]
    )

    next_lr = optimizer.param_groups[0]["lr"]

    synchronize_device()

    epoch_time = (
        time.perf_counter() - epoch_start
    )

    accuracy_gap = (

        train_metrics["Accuracy"]

        - validation_metrics["Accuracy"]

    ) * 100

    print("\nEPOCH RESULTS")
    print("-" * 70)

    print(
        f"Training Loss: "
        f"{train_metrics['Loss']:.6f}"
    )

    print(
        f"Validation Loss: "
        f"{validation_metrics['Loss']:.6f}"
    )

    print(
        f"Training Accuracy: "
        f"{train_metrics['Accuracy'] * 100:.4f}%"
    )

    print(
        f"Validation Accuracy: "
        f"{validation_metrics['Accuracy'] * 100:.4f}%"
    )

    print(
        f"Training Macro F1: "
        f"{train_metrics['Macro F1']:.6f}"
    )

    print(
        f"Validation Macro F1: "
        f"{validation_metrics['Macro F1']:.6f}"
    )

    print(
        f"Online Accuracy Gap: "
        f"{accuracy_gap:.4f} pp"
    )

    print(
        f"Learning Rate: {current_lr:.8f}"
    )

    print(
        f"Next Learning Rate: {next_lr:.8f}"
    )

    print(
        f"Epoch Time: {epoch_time:.2f} seconds"
    )

    # Save best model based on validation loss.

    is_best = (
        validation_metrics["Loss"]
        < best_validation_loss
    )

    if is_best:

        best_validation_loss = (
            validation_metrics["Loss"]
        )

        best_epoch = epoch

        save_checkpoint(
            BEST_MODEL_PATH,
            epoch,
            train_metrics,
            validation_metrics
        )

        print("Best Model: SAVED")

    # Early stopping.

    if (
        validation_metrics["Loss"]
        < early_stopping_reference - MIN_DELTA
    ):

        early_stopping_reference = (
            validation_metrics["Loss"]
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    history.append({

        "Epoch": epoch,

        "Training Loss":
            train_metrics["Loss"],

        "Validation Loss":
            validation_metrics["Loss"],

        "Training Accuracy":
            train_metrics["Accuracy"],

        "Validation Accuracy":
            validation_metrics["Accuracy"],

        "Training Precision":
            train_metrics["Precision"],

        "Validation Precision":
            validation_metrics["Precision"],

        "Training Recall":
            train_metrics["Recall"],

        "Validation Recall":
            validation_metrics["Recall"],

        "Training Macro F1":
            train_metrics["Macro F1"],

        "Validation Macro F1":
            validation_metrics["Macro F1"],

        "Online Accuracy Gap PP":
            accuracy_gap,

        "Learning Rate":
            current_lr,

        "Next Learning Rate":
            next_lr,

        "Epoch Time Seconds":
            epoch_time,

        "Best Checkpoint":
            is_best
    })

    pd.DataFrame(history).to_csv(

        RESULTS_DIR / "Training History.csv",

        index=False
    )

    save_checkpoint(

        LAST_MODEL_PATH,

        epoch,

        train_metrics,

        validation_metrics
    )

    print(
        "Early Stopping Counter:",
        f"{epochs_without_improvement}/"
        f"{EARLY_STOPPING_PATIENCE}"
    )

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        early_stopped = True

        print("\nEARLY STOPPING ACTIVATED")

        break


synchronize_device()

training_time = (
    time.perf_counter() - training_start
)

print("\nTRAINING LOOP: COMPLETED")

print("Completed Epochs:", len(history))
print("Best Epoch:", best_epoch)
print("Best Validation Loss:", best_validation_loss)
print("Early Stopping Activated:", early_stopped)
print("Training Time:", round(training_time, 2))


# ==========================================================
# 12. LOAD BEST CHECKPOINT
# ==========================================================

print("\n12. LOADING BEST CHECKPOINT")
print("-" * 70)

checkpoint = torch.load(

    BEST_MODEL_PATH,

    map_location="cpu",

    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()

print("Best Model Loaded: PASSED")
print("Best Epoch:", checkpoint["epoch"])


# ==========================================================
# 13. FINAL TRAINING AND VALIDATION PERFORMANCE
# ==========================================================

print("\n13. FINAL MODEL PERFORMANCE")
print("=" * 70)

print(
    "Evaluating best checkpoint "
    "without data augmentation..."
)

final_train_metrics = evaluate_loader(

    clean_train_loader,

    "Final Training Evaluation"
)

final_validation_metrics = evaluate_loader(

    validation_loader,

    "Final Validation Evaluation"
)

metrics_df = pd.DataFrame([

    {
        "Dataset": "Training",
        **final_train_metrics
    },

    {
        "Dataset": "Validation",
        **final_validation_metrics
    }
])

metrics_df.to_csv(

    RESULTS_DIR /
    "Training Validation Metrics.csv",

    index=False
)

print(
    metrics_df.round(6).to_string(
        index=False
    )
)


# ==========================================================
# 14. OVERFITTING ANALYSIS
# ==========================================================

print("\n14. OVERFITTING ANALYSIS")
print("=" * 70)

final_accuracy_gap = (

    final_train_metrics["Accuracy"]

    - final_validation_metrics["Accuracy"]

) * 100

final_f1_gap = (

    final_train_metrics["Macro F1"]

    - final_validation_metrics["Macro F1"]

) * 100

final_loss_gap = (

    final_validation_metrics["Loss"]

    - final_train_metrics["Loss"]
)

print(
    f"Training Accuracy: "
    f"{final_train_metrics['Accuracy'] * 100:.4f}%"
)

print(
    f"Validation Accuracy: "
    f"{final_validation_metrics['Accuracy'] * 100:.4f}%"
)

print(
    f"Accuracy Gap: "
    f"{final_accuracy_gap:.4f} pp"
)

print(
    f"Macro F1 Gap: "
    f"{final_f1_gap:.4f} pp"
)

print(
    f"Validation Training Loss Gap: "
    f"{final_loss_gap:.6f}"
)

if final_accuracy_gap > 5:

    gap_status = "HIGH GENERALIZATION GAP"

elif final_accuracy_gap > 2:

    gap_status = "MODERATE GENERALIZATION GAP"

else:

    gap_status = "LOW GENERALIZATION GAP"

print("Gap Assessment:", gap_status)

pd.DataFrame([{

    "Training Accuracy":
        final_train_metrics["Accuracy"],

    "Validation Accuracy":
        final_validation_metrics["Accuracy"],

    "Training Loss":
        final_train_metrics["Loss"],

    "Validation Loss":
        final_validation_metrics["Loss"],

    "Accuracy Gap PP":
        final_accuracy_gap,

    "Macro F1 Gap PP":
        final_f1_gap,

    "Loss Gap":
        final_loss_gap,

    "Gap Assessment":
        gap_status

}]).to_csv(

    RESULTS_DIR / "Overfitting Analysis.csv",

    index=False
)


# ==========================================================
# 15. PROBABILITY VERIFICATION
# ==========================================================

print("\n15. PROBABILITY VERIFICATION")
print("-" * 70)

images, labels = next(
    iter(validation_loader)
)

model.eval()

with torch.inference_mode():

    logits = model(
        images[:5].to(DEVICE)
    )

    probabilities = torch.softmax(

        logits,

        dim=1

    ).cpu().numpy()

assert probabilities.shape == (5, 10)

assert np.isfinite(probabilities).all()

assert np.all(probabilities >= 0)

assert np.all(probabilities <= 1)

assert np.allclose(

    probabilities.sum(axis=1),

    1.0,

    atol=1e-6
)

print("Probability Shape:", probabilities.shape)
print("Probability Sum: PASSED")
print("Probability Verification: PASSED")


# ==========================================================
# 16. FINAL TRAINING SUMMARY
# ==========================================================

model_size = (

    BEST_MODEL_PATH.stat().st_size

    / (1024 ** 2)
)

summary = {

    "Model": "Modified VGG16",

    "Approach": "End to End Deep Learning",

    "Device": str(DEVICE),

    "Pretrained Weights": "ImageNet V1",

    "Training Method": "Full Fine Tuning",

    "Pooling": "Global Average Pooling",

    "Training Images": len(train_dataset),

    "Validation Images": len(validation_dataset),

    "Image Size": IMAGE_SIZE,

    "Batch Size": BATCH_SIZE,

    "Maximum Epochs": MAX_EPOCHS,

    "Completed Epochs": len(history),

    "Best Epoch": best_epoch,

    "Early Stopping Activated": early_stopped,

    "Original Parameters": original_parameters,

    "Total Parameters": total_parameters,

    "Trainable Parameters": trainable_parameters,

    "Parameter Reduction Percentage":
        parameter_reduction,

    "Optimizer": "AdamW",

    "Initial Learning Rate": LEARNING_RATE,

    "Weight Decay": WEIGHT_DECAY,

    "Dropout": DROPOUT,

    "Loss Function": "CrossEntropyLoss",

    "Training Accuracy":
        final_train_metrics["Accuracy"],

    "Validation Accuracy":
        final_validation_metrics["Accuracy"],

    "Training Loss":
        final_train_metrics["Loss"],

    "Validation Loss":
        final_validation_metrics["Loss"],

    "Training Macro F1":
        final_train_metrics["Macro F1"],

    "Validation Macro F1":
        final_validation_metrics["Macro F1"],

    "Accuracy Gap PP":
        final_accuracy_gap,

    "Macro F1 Gap PP":
        final_f1_gap,

    "Training Time Seconds":
        training_time,

    "Model Size MB":
        model_size,

    "Random Seed": SEED,

    "Test Dataset Used": False
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(

    RESULTS_DIR / "Training Summary.csv",

    index=False
)

print("\n" + "=" * 70)
print("VGG16 TRAINING SUMMARY")
print("=" * 70)

print(
    summary_df.T.to_string(
        header=False
    )
)

print("\nBest Model Path:", BEST_MODEL_PATH)
print("Last Model Path:", LAST_MODEL_PATH)
print("Results Directory:", RESULTS_DIR)

print("\nTest Dataset Used: NO")

print("\n" + "=" * 70)
print("VGG16 TRAINING: COMPLETED")
print("=" * 70)
