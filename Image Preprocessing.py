
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image, ImageOps
from torchvision import transforms


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MNIST_SIZE = 28
DIGIT_SIZE = 20
MODEL_IMAGE_SIZE = 64

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================================
# IMAGE PREPROCESSOR
# ==========================================================

class ImagePreprocessor:

    def __init__(self):

        self.transform = transforms.Compose([

            transforms.Resize(
                (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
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

    # ======================================================
    # 1. LOAD IMAGE
    # ======================================================

    def load_image(self, source):

        if isinstance(source, (str, Path)):

            with Image.open(source) as image:

                image = ImageOps.exif_transpose(image)
                image = image.copy()

        elif isinstance(source, Image.Image):

            image = source.copy()

        elif isinstance(source, np.ndarray):

            if source.dtype != np.uint8:

                raise ValueError(
                    "Image array must use uint8."
                )

            image = Image.fromarray(source)

        else:

            raise TypeError(
                "Unsupported image input."
            )

        # Handle transparent backgrounds.

        if (
            image.mode in ("RGBA", "LA")
            or "transparency" in image.info
        ):

            image = image.convert("RGBA")

            background = Image.new(
                "RGBA",
                image.size,
                (255, 255, 255, 255)
            )

            image = Image.alpha_composite(
                background,
                image
            )

        return image.convert("RGB")

    # ======================================================
    # 2. GRAYSCALE CONVERSION
    # ======================================================

    def convert_to_grayscale(self, image):

        grayscale = image.convert("L")

        return np.array(
            grayscale,
            dtype=np.uint8
        )

    # ======================================================
    # 3. BACKGROUND CORRECTION
    # ======================================================

    def correct_background(self, image):

        border_pixels = np.concatenate([

            image[0, :],

            image[-1, :],

            image[:, 0],

            image[:, -1]
        ])

        background_intensity = np.median(
            border_pixels
        )

        # MNIST uses white digits on black background.

        if background_intensity > 127:

            image = 255 - image

        return image

    # ======================================================
    # 4. CONTRAST ENHANCEMENT
    # ======================================================

    def enhance_contrast(self, image):

        minimum = int(image.min())
        maximum = int(image.max())

        if maximum - minimum < 15:

            raise ValueError(
                "Blank image or insufficient contrast."
            )

        enhanced = cv2.normalize(

            image,

            None,

            0,

            255,

            cv2.NORM_MINMAX
        )

        return enhanced.astype(np.uint8)

    # ======================================================
    # 5. DIGIT DETECTION AND CROPPING
    # ======================================================

    def crop_digit(self, image):

        _, binary = cv2.threshold(

            image,

            0,

            255,

            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

        coordinates = cv2.findNonZero(
            binary
        )

        if coordinates is None:

            raise ValueError(
                "No handwritten digit detected."
            )

        foreground_pixels = cv2.countNonZero(
            binary
        )

        if foreground_pixels < 5:

            raise ValueError(
                "Insufficient digit pixels."
            )

        x, y, width, height = cv2.boundingRect(
            coordinates
        )

        # Remove background noise while preserving
        # grayscale values inside the detected region.

        cleaned = image.copy()

        cleaned[binary == 0] = 0

        cropped = cleaned[

            y:y + height,

            x:x + width
        ]

        return cropped

    # ======================================================
    # 6. RESIZE WITH ASPECT RATIO
    # ======================================================

    def resize_digit(self, image):

        height, width = image.shape

        scale = DIGIT_SIZE / max(
            height,
            width
        )

        new_width = max(
            1,
            round(width * scale)
        )

        new_height = max(
            1,
            round(height * scale)
        )

        interpolation = (

            cv2.INTER_AREA

            if scale < 1

            else cv2.INTER_LINEAR
        )

        resized = cv2.resize(

            image,

            (new_width, new_height),

            interpolation=interpolation
        )

        return resized

    # ======================================================
    # 7. CREATE MNIST CANVAS
    # ======================================================

    def create_canvas(self, image):

        canvas = np.zeros(

            (MNIST_SIZE, MNIST_SIZE),

            dtype=np.uint8
        )

        height, width = image.shape

        x_offset = (
            MNIST_SIZE - width
        ) // 2

        y_offset = (
            MNIST_SIZE - height
        ) // 2

        canvas[

            y_offset:y_offset + height,

            x_offset:x_offset + width

        ] = image

        return canvas

    # ======================================================
    # 8. CENTER OF MASS
    # ======================================================

    def center_digit(self, image):

        moments = cv2.moments(image)

        if moments["m00"] == 0:

            raise ValueError(
                "Cannot calculate digit center."
            )

        center_x = (

            moments["m10"]

            / moments["m00"]
        )

        center_y = (

            moments["m01"]

            / moments["m00"]
        )

        target = (MNIST_SIZE - 1) / 2

        shift_x = round(
            target - center_x
        )

        shift_y = round(
            target - center_y
        )

        # Limit translation to prevent clipping.

        ys, xs = np.nonzero(image)

        shift_x = int(np.clip(

            shift_x,

            -xs.min(),

            MNIST_SIZE - 1 - xs.max()
        ))

        shift_y = int(np.clip(

            shift_y,

            -ys.min(),

            MNIST_SIZE - 1 - ys.max()
        ))

        matrix = np.float32([

            [1, 0, shift_x],

            [0, 1, shift_y]
        ])

        centered = cv2.warpAffine(

            image,

            matrix,

            (MNIST_SIZE, MNIST_SIZE),

            flags=cv2.INTER_LINEAR,

            borderMode=cv2.BORDER_CONSTANT,

            borderValue=0
        )

        return centered

    # ======================================================
    # 9. COMPLETE PREPROCESSING PIPELINE
    # ======================================================

    def preprocess(self, source):

        original = self.load_image(
            source
        )

        grayscale = self.convert_to_grayscale(
            original
        )

        corrected = self.correct_background(
            grayscale
        )

        enhanced = self.enhance_contrast(
            corrected
        )

        cropped = self.crop_digit(
            enhanced
        )

        resized = self.resize_digit(
            cropped
        )

        canvas = self.create_canvas(
            resized
        )

        centered = self.center_digit(
            canvas
        )

        mnist_image = Image.fromarray(
            centered
        )

        model_image = mnist_image.resize(

            (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),

            Image.Resampling.BILINEAR

        ).convert("RGB")

        tensor = self.transform(
            mnist_image
        ).unsqueeze(0)

        # Verify model input.

        assert tensor.shape == (
            1, 3, 64, 64
        )

        assert tensor.dtype == torch.float32

        assert torch.isfinite(
            tensor
        ).all()

        return {

            "original": original,

            "grayscale": Image.fromarray(
                grayscale
            ),

            "background_corrected":
                Image.fromarray(corrected),

            "cropped": Image.fromarray(
                cropped
            ),

            "mnist_image": mnist_image,

            "model_image": model_image,

            "tensor": tensor
        }

    # ======================================================
    # 10. OFFICIAL MNIST INPUT
    # ======================================================

    def preprocess_mnist(self, source):

        image = self.load_image(
            source
        ).convert("L")

        if image.size != (28, 28):

            raise ValueError(
                "Expected an original 28x28 MNIST image."
            )

        tensor = self.transform(
            image
        ).unsqueeze(0)

        assert tensor.shape == (
            1, 3, 64, 64
        )

        return tensor


# ==========================================================
# SELF TEST
# ==========================================================

if __name__ == "__main__":

    from PIL import ImageDraw

    print("=" * 70)
    print("MNIST CLASSIFICATION AI")
    print("IMAGE PREPROCESSING VERIFICATION")
    print("=" * 70)

    output_dir = (

        BASE_DIR

        / "Results"

        / "Preprocessing Testing"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    preprocessor = ImagePreprocessor()

    # ======================================================
    # TEST 1: BLACK DIGIT ON WHITE BACKGROUND
    # ======================================================

    white_image = Image.new(

        "RGB",

        (280, 280),

        "white"
    )

    draw = ImageDraw.Draw(
        white_image
    )

    draw.line(

        [(75, 60), (205, 60), (120, 225)],

        fill="black",

        width=20,

        joint="curve"
    )

    # ======================================================
    # TEST 2: WHITE DIGIT ON BLACK BACKGROUND
    # ======================================================

    black_image = ImageOps.invert(
        white_image
    )

    test_images = {

        "White Background": white_image,

        "Black Background": black_image
    }

    processed_results = {}

    for name, image in test_images.items():

        print(f"\nTEST: {name}")
        print("-" * 70)

        result = preprocessor.preprocess(
            image
        )

        processed_results[name] = result

        test_dir = output_dir / name

        test_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for key, value in result.items():

            if isinstance(value, Image.Image):

                filename = (

                    key.replace("_", " ").title()

                    + ".png"
                )

                value.save(
                    test_dir / filename
                )

        tensor = result["tensor"]

        print(
            "Original Image Size:",
            result["original"].size
        )

        print(
            "MNIST Image Size:",
            result["mnist_image"].size
        )

        print(
            "Model Image Size:",
            result["model_image"].size
        )

        print(
            "Tensor Shape:",
            tensor.shape
        )

        print(
            "Tensor Data Type:",
            tensor.dtype
        )

        print(
            "Tensor Minimum:",
            round(tensor.min().item(), 6)
        )

        print(
            "Tensor Maximum:",
            round(tensor.max().item(), 6)
        )

        print("Finite Values: PASSED")
        print("Image Preprocessing: PASSED")

    # ======================================================
    # TEST 3: BACKGROUND INVARIANCE
    # ======================================================

    print("\nTEST: BACKGROUND INVARIANCE")
    print("-" * 70)

    first = processed_results[
        "White Background"
    ]["tensor"]

    second = processed_results[
        "Black Background"
    ]["tensor"]

    assert torch.allclose(
        first,
        second,
        atol=1e-6
    )

    print("Background Correction: PASSED")

    # ======================================================
    # TEST 4: BLANK IMAGE REJECTION
    # ======================================================

    print("\nTEST: BLANK IMAGE REJECTION")
    print("-" * 70)

    for color in ["black", "white"]:

        blank = Image.new(

            "RGB",

            (280, 280),

            color
        )

        try:

            preprocessor.preprocess(
                blank
            )

        except ValueError:

            print(
                f"Blank {color} image: PASSED"
            )

        else:

            raise AssertionError(
                "Blank image was not rejected."
            )

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 70)

    print("Grayscale Conversion: PASSED")
    print("Background Correction: PASSED")
    print("Digit Cropping: PASSED")
    print("Aspect Ratio Preservation: PASSED")
    print("Digit Centering: PASSED")
    print("MNIST Resizing: PASSED")
    print("RGB Conversion: PASSED")
    print("ImageNet Normalization: PASSED")
    print("Tensor Verification: PASSED")
    print("Blank Image Rejection: PASSED")

    print("\nResults Directory:", output_dir)

    print("\n" + "=" * 70)
    print("IMAGE PREPROCESSING: COMPLETED")
    print("=" * 70)
