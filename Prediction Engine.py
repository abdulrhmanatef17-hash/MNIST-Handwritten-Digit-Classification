
from pathlib import Path
from time import perf_counter

import importlib.util
import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from torchvision import models


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "Models"
RESULTS_DIR = BASE_DIR / "Results"

SVM_PATH = (
    MODELS_DIR
    / "Approach 1"
    / "SVM Pipeline.joblib"
)

RESNET_PATH = (
    MODELS_DIR
    / "Approach 2"
    / "ResNet50"
    / "Best ResNet50.pth"
)

VGG_PATH = (
    MODELS_DIR
    / "Approach 2"
    / "VGG16"
    / "Best VGG16.pth"
)

NUM_CLASSES = 10
IMAGE_SIZE = 64
FEATURE_SIZE = 2048

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================================
# IMPORT IMAGE PREPROCESSOR
# ==========================================================

# Dynamic import allows Python filenames with spaces.

spec = importlib.util.spec_from_file_location(

    "image_preprocessing",

    BASE_DIR / "Image Preprocessing.py"
)

preprocessing_module = (
    importlib.util.module_from_spec(spec)
)

spec.loader.exec_module(
    preprocessing_module
)

ImagePreprocessor = (
    preprocessing_module.ImagePreprocessor
)


# ==========================================================
# PREDICTION ENGINE
# ==========================================================

class PredictionEngine:

    def __init__(self):

        self.device = self.select_device()

        self.preprocessor = ImagePreprocessor()

        self.model_names = [

            "ResNet50 + SVM",

            "ResNet50 End to End",

            "VGG16 End to End"
        ]

        self.feature_extractor = None
        self.svm_pipeline = None
        self.resnet_model = None
        self.vgg_model = None

        self.resnet_checkpoint = None
        self.vgg_checkpoint = None

        self.loaded = False

    # ======================================================
    # 1. DEVICE SELECTION
    # ======================================================

    def select_device(self):

        if torch.backends.mps.is_available():

            return torch.device("mps")

        if torch.cuda.is_available():

            return torch.device("cuda")

        return torch.device("cpu")

    def synchronize(self):

        if self.device.type == "mps":

            torch.mps.synchronize()

        elif self.device.type == "cuda":

            torch.cuda.synchronize()

    # ======================================================
    # 2. MODEL FILE VERIFICATION
    # ======================================================

    def verify_model_files(self):

        paths = [

            SVM_PATH,

            RESNET_PATH,

            VGG_PATH
        ]

        for path in paths:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Model not found: {path}"
                )

            size = (

                path.stat().st_size

                / (1024 ** 2)
            )

            print(f"{path.name}: FOUND")

            print(
                f"File Size: {size:.2f} MiB"
            )

        print("Model Files: PASSED")

    # ======================================================
    # 3. LOAD FROZEN RESNET50 FEATURE EXTRACTOR
    # ======================================================

    def load_feature_extractor(self):

        weights = (
            models.ResNet50_Weights.IMAGENET1K_V2
        )

        model = models.resnet50(
            weights=weights
        )

        model.fc = nn.Identity()

        for parameter in model.parameters():

            parameter.requires_grad = False

        model = model.to(self.device)

        model.eval()

        self.feature_extractor = model

        total_parameters = sum(

            parameter.numel()

            for parameter in model.parameters()
        )

        print("Architecture: Frozen ResNet50")
        print("Weights: ImageNet V2")
        print("Feature Size:", FEATURE_SIZE)
        print("Parameters:", total_parameters)
        print("Device:", self.device)
        print("Feature Extractor: LOADED")

    # ======================================================
    # 4. LOAD SVM PIPELINE
    # ======================================================

    def load_svm(self):

        pipeline = joblib.load(
            SVM_PATH
        )

        if not hasattr(pipeline, "predict"):

            raise TypeError(
                "Invalid SVM pipeline."
            )

        if not hasattr(
            pipeline,
            "predict_proba"
        ):

            raise TypeError(
                "SVM probability prediction unavailable."
            )

        classes = np.asarray(
            pipeline.classes_
        )

        if not np.array_equal(

            np.sort(classes),

            np.arange(NUM_CLASSES)
        ):

            raise ValueError(
                "Unexpected SVM classes."
            )

        if pipeline.n_features_in_ != FEATURE_SIZE:

            raise ValueError(
                "Unexpected SVM input feature size."
            )

        self.svm_pipeline = pipeline

        print("Architecture: SVM Pipeline")
        print("Device: CPU")
        print("Input Features:", FEATURE_SIZE)
        print("Classes:", classes.tolist())

        if hasattr(pipeline, "named_steps"):

            print(
                "Pipeline Steps:",
                list(pipeline.named_steps.keys())
            )

            selector = pipeline.named_steps.get(
                "feature_selection"
            )

            if selector is not None:

                selected = int(
                    selector.get_support().sum()
                )

                print(
                    "Selected Features:",
                    selected
                )

        print("Probability Prediction: ENABLED")
        print("SVM Pipeline: LOADED")

    # ======================================================
    # 5. CHECKPOINT VERIFICATION
    # ======================================================

    def verify_checkpoint(self, checkpoint):

        if checkpoint["num_classes"] != NUM_CLASSES:

            raise ValueError(
                "Unexpected number of classes."
            )

        if checkpoint["image_size"] != IMAGE_SIZE:

            raise ValueError(
                "Unexpected model image size."
            )

        if not np.allclose(

            checkpoint["mean"],

            MEAN
        ):

            raise ValueError(
                "Normalization mean mismatch."
            )

        if not np.allclose(

            checkpoint["std"],

            STD
        ):

            raise ValueError(
                "Normalization standard deviation mismatch."
            )

        if list(checkpoint["class_names"]) != list(
            range(NUM_CLASSES)
        ):

            raise ValueError(
                "Unexpected checkpoint class ordering."
            )

    # ======================================================
    # 6. LOAD END TO END RESNET50
    # ======================================================

    def load_resnet50(self):

        checkpoint = torch.load(

            RESNET_PATH,

            map_location="cpu",

            weights_only=True
        )

        self.verify_checkpoint(
            checkpoint
        )

        dropout = float(
            checkpoint["dropout"]
        )

        model = models.resnet50(
            weights=None
        )

        model.fc = nn.Sequential(

            nn.Dropout(p=dropout),

            nn.Linear(
                2048,
                NUM_CLASSES
            )
        )

        model.load_state_dict(

            checkpoint["model_state_dict"],

            strict=True
        )

        model = model.to(self.device)

        model.eval()

        self.resnet_model = model

        self.resnet_checkpoint = checkpoint

        total_parameters = sum(

            parameter.numel()

            for parameter in model.parameters()
        )

        assert total_parameters == 23528522

        print("Architecture: ResNet50")
        print("Best Epoch:", checkpoint["epoch"])
        print("Parameters:", total_parameters)
        print("Device:", self.device)
        print("ResNet50: LOADED")

    # ======================================================
    # 7. LOAD MODIFIED VGG16
    # ======================================================

    def load_vgg16(self):

        checkpoint = torch.load(

            VGG_PATH,

            map_location="cpu",

            weights_only=True
        )

        self.verify_checkpoint(
            checkpoint
        )

        dropout = float(
            checkpoint["dropout"]
        )

        model = models.vgg16(
            weights=None
        )

        model.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        model.classifier = nn.Sequential(

            nn.Dropout(p=dropout),

            nn.Linear(
                512,
                NUM_CLASSES
            )
        )

        model.load_state_dict(

            checkpoint["model_state_dict"],

            strict=True
        )

        model = model.to(self.device)

        model.eval()

        self.vgg_model = model

        self.vgg_checkpoint = checkpoint

        total_parameters = sum(

            parameter.numel()

            for parameter in model.parameters()
        )

        assert total_parameters == 14719818

        print("Architecture: Modified VGG16")
        print("Pooling: Global Average Pooling")
        print("Best Epoch:", checkpoint["epoch"])
        print("Parameters:", total_parameters)
        print("Device:", self.device)
        print("VGG16: LOADED")

    # ======================================================
    # 8. LOAD ALL MODELS
    # ======================================================

    def load_models(self):

        if self.loaded:

            return

        start = perf_counter()

        print("\nVERIFYING MODEL FILES")
        print("-" * 70)

        self.verify_model_files()

        print("\nLOADING FEATURE EXTRACTOR")
        print("-" * 70)

        self.load_feature_extractor()

        print("\nLOADING SVM PIPELINE")
        print("-" * 70)

        self.load_svm()

        print("\nLOADING RESNET50")
        print("-" * 70)

        self.load_resnet50()

        print("\nLOADING VGG16")
        print("-" * 70)

        self.load_vgg16()

        self.synchronize()

        self.loaded = True

        elapsed = perf_counter() - start

        print("\nALL MODELS: LOADED")

        print(
            f"Model Loading Time: {elapsed:.4f} seconds"
        )

    # ======================================================
    # 9. VERIFY INPUT TENSOR
    # ======================================================

    def verify_tensor(self, tensor):

        if not isinstance(tensor, torch.Tensor):

            raise TypeError(
                "Input must be a PyTorch tensor."
            )

        if tensor.shape != (1, 3, 64, 64):

            raise ValueError(
                f"Invalid input shape: {tensor.shape}"
            )

        if tensor.dtype != torch.float32:

            raise ValueError(
                "Expected float32 input."
            )

        if not torch.isfinite(tensor).all():

            raise ValueError(
                "Input contains invalid values."
            )

    # ======================================================
    # 10. PROBABILITY VERIFICATION
    # ======================================================

    def verify_probabilities(self, probabilities):

        probabilities = np.asarray(

            probabilities,

            dtype=np.float64
        ).reshape(-1)

        if probabilities.shape != (NUM_CLASSES,):

            raise ValueError(
                "Expected 10 class probabilities."
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Invalid probability values."
            )

        if np.any(probabilities < 0):

            raise ValueError(
                "Negative probability detected."
            )

        if np.any(probabilities > 1):

            raise ValueError(
                "Probability greater than one."
            )

        total = probabilities.sum()

        if not np.isclose(

            total,

            1.0,

            atol=1e-5,

            rtol=0
        ):

            raise ValueError(
                f"Invalid probability sum: {total}"
            )

        # Correct minor floating-point differences.

        probabilities /= total

        return probabilities

    # ======================================================
    # 11. FORMAT PREDICTION RESULT
    # ======================================================

    def create_result(

        self,

        model_name,

        predicted_digit,

        probabilities,

        elapsed
    ):

        probabilities = self.verify_probabilities(
            probabilities
        )

        predicted_digit = int(
            predicted_digit
        )

        if predicted_digit not in range(NUM_CLASSES):

            raise ValueError(
                "Invalid predicted digit."
            )

        confidence = float(

            probabilities[predicted_digit]
        )

        highest_probability_digit = int(

            probabilities.argmax()
        )

        return {

            "model": model_name,

            "predicted_digit": predicted_digit,

            "confidence": confidence,

            "probabilities": {

                digit: float(probabilities[digit])

                for digit in range(NUM_CLASSES)
            },

            "highest_probability_digit":
                highest_probability_digit,

            "probability_prediction_agreement": (

                predicted_digit

                == highest_probability_digit
            ),

            "inference_time_seconds": elapsed,

            "inference_time_ms": elapsed * 1000
        }

    # ======================================================
    # 12. APPROACH 1 - RESNET50 + SVM
    # ======================================================

    @torch.inference_mode()
    def predict_svm(self, tensor):

        self.verify_tensor(tensor)

        self.synchronize()

        start = perf_counter()

        tensor = tensor.to(self.device)

        features = self.feature_extractor(
            tensor
        )

        features = features.flatten(
            start_dim=1
        )

        features = (

            features

            .cpu()

            .numpy()
        )

        assert features.shape == (
            1, FEATURE_SIZE
        )

        assert np.isfinite(features).all()

        # The saved pipeline performs feature
        # selection and scaling internally.

        predicted_digit = int(

            self.svm_pipeline.predict(
                features
            )[0]
        )

        raw_probabilities = (

            self.svm_pipeline.predict_proba(
                features
            )[0]
        )

        classes = np.asarray(
            self.svm_pipeline.classes_
        )

        probabilities = np.zeros(

            NUM_CLASSES,

            dtype=np.float64
        )

        for index, digit in enumerate(classes):

            probabilities[int(digit)] = (

                raw_probabilities[index]
            )

        self.synchronize()

        elapsed = perf_counter() - start

        return self.create_result(

            "ResNet50 + SVM",

            predicted_digit,

            probabilities,

            elapsed
        )

    # ======================================================
    # 13. END TO END PREDICTION
    # ======================================================

    @torch.inference_mode()
    def predict_deep_model(

        self,

        tensor,

        model,

        model_name
    ):

        self.verify_tensor(tensor)

        self.synchronize()

        start = perf_counter()

        tensor = tensor.to(self.device)

        logits = model(tensor)

        assert logits.shape == (
            1, NUM_CLASSES
        )

        assert torch.isfinite(logits).all()

        probabilities = torch.softmax(

            logits,

            dim=1
        )

        probabilities = (

            probabilities[0]

            .cpu()

            .numpy()
        )

        predicted_digit = int(

            probabilities.argmax()
        )

        self.synchronize()

        elapsed = perf_counter() - start

        return self.create_result(

            model_name,

            predicted_digit,

            probabilities,

            elapsed
        )

    # ======================================================
    # 14. PREDICT USING ALL MODELS
    # ======================================================

    def predict_tensor(self, tensor):

        if not self.loaded:

            raise RuntimeError(
                "Load models before prediction."
            )

        self.verify_tensor(tensor)

        svm_result = self.predict_svm(
            tensor
        )

        resnet_result = self.predict_deep_model(

            tensor,

            self.resnet_model,

            "ResNet50 End to End"
        )

        vgg_result = self.predict_deep_model(

            tensor,

            self.vgg_model,

            "VGG16 End to End"
        )

        return [

            svm_result,

            resnet_result,

            vgg_result
        ]

    # ======================================================
    # 15. PREDICT UPLOADED OR DRAWN IMAGE
    # ======================================================

    def predict_image(self, source):

        start = perf_counter()

        processed = self.preprocessor.preprocess(
            source
        )

        preprocessing_time = (

            perf_counter() - start
        )

        predictions = self.predict_tensor(

            processed["tensor"]
        )

        digits = [

            result["predicted_digit"]

            for result in predictions
        ]

        return {

            "preprocessing": processed,

            "preprocessing_time_ms":
                preprocessing_time * 1000,

            "predictions": predictions,

            "model_agreement":
                len(set(digits)) == 1,

            "predicted_digits": digits
        }

    # ======================================================
    # 16. PREDICT ORIGINAL MNIST IMAGE
    # ======================================================

    def predict_mnist(self, source):

        tensor = (

            self.preprocessor.preprocess_mnist(
                source
            )
        )

        return self.predict_tensor(
            tensor
        )

    # ======================================================
    # 17. WARM UP MODELS
    # ======================================================

    def warmup(self):

        if not self.loaded:

            raise RuntimeError(
                "Models are not loaded."
            )

        dummy = torch.zeros(

            (1, 3, IMAGE_SIZE, IMAGE_SIZE),

            dtype=torch.float32
        )

        self.predict_tensor(dummy)

        self.synchronize()

        print("Model Warmup: COMPLETED")

    # ======================================================
    # 18. MODEL INFORMATION
    # ======================================================

    def get_model_information(self):

        if not self.loaded:

            raise RuntimeError(
                "Models are not loaded."
            )

        return [

            {

                "Model": "ResNet50 + SVM",

                "Device": (
                    f"{self.device} + CPU"
                ),

                "Feature Size": FEATURE_SIZE,

                "Best Epoch": None,

                "Test Accuracy": 0.9719
            },

            {

                "Model": "ResNet50 End to End",

                "Device": str(self.device),

                "Feature Size": 2048,

                "Best Epoch":
                    self.resnet_checkpoint["epoch"],

                "Test Accuracy": 0.9958
            },

            {

                "Model": "VGG16 End to End",

                "Device": str(self.device),

                "Feature Size": 512,

                "Best Epoch":
                    self.vgg_checkpoint["epoch"],

                "Test Accuracy": 0.9962
            }
        ]


# ==========================================================
# SELF TEST
# ==========================================================

if __name__ == "__main__":

    from torchvision.datasets import MNIST

    print("=" * 70)
    print("MNIST CLASSIFICATION AI")
    print("PREDICTION ENGINE VERIFICATION")
    print("=" * 70)

    engine = PredictionEngine()

    print("\n1. DEVICE CONFIGURATION")
    print("-" * 70)

    print("Deep Learning Device:", engine.device)
    print("SVM Device: CPU")

    print("\n2. LOADING ALL MODELS")
    print("=" * 70)

    engine.load_models()

    print("\n3. MODEL INFORMATION")
    print("=" * 70)

    information = pd.DataFrame(

        engine.get_model_information()
    )

    print(
        information.to_string(index=False)
    )

    print("\n4. MODEL WARMUP")
    print("=" * 70)

    engine.warmup()

    print("\n5. LOADING MNIST TEST SAMPLE")
    print("=" * 70)

    dataset = MNIST(

        root=str(BASE_DIR / "Dataset"),

        train=False,

        download=False
    )

    sample_index = 0

    image, actual_label = dataset[
        sample_index
    ]

    print("Sample Index:", sample_index)
    print("Actual Digit:", actual_label)
    print("Original Image Size:", image.size)

    print("\n6. PREDICTING WITH ALL MODELS")
    print("=" * 70)

    predictions = engine.predict_mnist(
        image
    )

    rows = []

    for result in predictions:

        print("\nModel:", result["model"])

        print(
            "Predicted Digit:",
            result["predicted_digit"]
        )

        print(

            "Confidence:",

            f"{result['confidence'] * 100:.6f}%"
        )

        print(

            "Inference Time:",

            f"{result['inference_time_ms']:.4f} ms"
        )

        correct = (

            result["predicted_digit"]

            == actual_label
        )

        print("Correct Prediction:", correct)

        print("\nClass Probabilities:")

        for digit, probability in (

            result["probabilities"].items()
        ):

            print(

                f"Digit {digit}: "

                f"{probability * 100:.6f}%"
            )

        total = sum(

            result["probabilities"].values()
        )

        assert np.isclose(
            total,
            1.0,
            atol=1e-10
        )

        print(
            f"Probability Sum: {total * 100:.6f}%"
        )

        print("Probability Verification: PASSED")

        row = {

            "Model": result["model"],

            "Actual Digit": actual_label,

            "Predicted Digit":
                result["predicted_digit"],

            "Confidence":
                result["confidence"],

            "Correct": correct,

            "Inference Time MS":
                result["inference_time_ms"]
        }

        for digit in range(NUM_CLASSES):

            row[f"Probability {digit}"] = (

                result["probabilities"][digit]
            )

        rows.append(row)

    print("\n7. MODEL AGREEMENT")
    print("=" * 70)

    predicted_digits = [

        result["predicted_digit"]

        for result in predictions
    ]

    agreement = len(set(predicted_digits)) == 1

    print("Predicted Digits:", predicted_digits)
    print("Model Agreement:", agreement)

    print("\n8. EXTERNAL IMAGE PIPELINE TEST")
    print("=" * 70)

    from PIL import Image, ImageDraw

    drawing = Image.new(

        "RGB",

        (280, 280),

        "black"
    )

    draw = ImageDraw.Draw(drawing)

    draw.line(

        [(75, 60), (205, 60), (120, 225)],

        fill="white",

        width=20,

        joint="curve"
    )

    external_result = engine.predict_image(
        drawing
    )

    print(

        "Preprocessing Time:",

        f"{external_result['preprocessing_time_ms']:.4f} ms"
    )

    for result in external_result["predictions"]:

        print(

            result["model"],

            "->",

            result["predicted_digit"]
        )

    print("External Image Pipeline: PASSED")

    print("\n9. SAVING VERIFICATION RESULTS")
    print("=" * 70)

    output_dir = (

        RESULTS_DIR

        / "Prediction Engine Testing"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    image.save(

        output_dir / "MNIST Test Sample.png"
    )

    drawing.save(

        output_dir / "External Test Image.png"
    )

    external_result["preprocessing"][

        "mnist_image"

    ].save(

        output_dir / "Processed External Image.png"
    )

    prediction_df = pd.DataFrame(rows)

    prediction_df.to_csv(

        output_dir / "Sample Predictions.csv",

        index=False
    )

    information.to_csv(

        output_dir / "Model Information.csv",

        index=False
    )

    print("Prediction Results: SAVED")

    print("\n10. FINAL VERIFICATION")
    print("=" * 70)

    print("Model Loading: PASSED")
    print("Feature Extraction: PASSED")
    print("SVM Prediction: PASSED")
    print("ResNet50 Prediction: PASSED")
    print("VGG16 Prediction: PASSED")
    print("Probability Verification: PASSED")
    print("MNIST Prediction Pipeline: PASSED")
    print("External Image Pipeline: PASSED")
    print("Inference Time Measurement: PASSED")
    print("Model Retraining: NOT PERFORMED")

    print("\nResults Directory:", output_dir)

    print("\n" + "=" * 70)
    print("PREDICTION ENGINE: COMPLETED")
    print("=" * 70)
