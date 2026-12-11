
import sys
import io
import importlib.util

from pathlib import Path
from datetime import datetime

import pandas as pd

from PIL import Image, ImageOps

from PySide6.QtCore import (
    Qt,
    QPointF,
    QByteArray,
    QBuffer,
    QIODevice
)

from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QPixmap
)

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QTabWidget,
    QSlider,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView
)


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = (
    BASE_DIR / "Results" / "Application Predictions"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
# APPLICATION STYLE
# ==========================================================

STYLE = """
QMainWindow, QWidget {
    background-color: #0B1220;
    color: #E2E8F0;
    font-family: Arial;
    font-size: 13px;
}

QFrame#Card {
    background-color: #111C2E;
    border: 1px solid #263449;
    border-radius: 12px;
}

QFrame#Card QLabel {
    background: transparent;
}

QLabel#Title {
    font-size: 27px;
    font-weight: bold;
    color: #F8FAFC;
}

QLabel#Subtitle {
    font-size: 13px;
    color: #94A3B8;
}

QLabel#SectionTitle {
    font-size: 17px;
    font-weight: bold;
    color: #F8FAFC;
}

QLabel#Digit {
    font-size: 48px;
    font-weight: bold;
    color: #38BDF8;
}

QLabel#Confidence {
    font-size: 17px;
    font-weight: bold;
    color: #34D399;
}

QPushButton {
    background-color: #243247;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 10px 14px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #334155;
}

QPushButton#PrimaryButton {
    background-color: #2563EB;
    border: none;
    color: white;
    font-size: 15px;
    padding: 14px;
}

QPushButton#PrimaryButton:hover {
    background-color: #1D4ED8;
}

QPushButton:disabled {
    background-color: #334155;
    color: #64748B;
}

QTabWidget::pane {
    border: 1px solid #263449;
    border-radius: 8px;
}

QTabBar::tab {
    background-color: #172235;
    color: #94A3B8;
    padding: 12px 24px;
}

QTabBar::tab:selected {
    background-color: #2563EB;
    color: white;
}

QProgressBar {
    background-color: #263449;
    border: none;
    border-radius: 4px;
    min-height: 9px;
    max-height: 9px;
}

QProgressBar::chunk {
    background-color: #38BDF8;
    border-radius: 4px;
}

QTableWidget {
    background-color: #111C2E;
    alternate-background-color: #172235;
    gridline-color: #263449;
    border: 1px solid #263449;
    border-radius: 8px;
}

QHeaderView::section {
    background-color: #243247;
    color: #E2E8F0;
    padding: 8px;
    border: none;
}

QScrollArea {
    border: none;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #334155;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #38BDF8;
    width: 16px;
    margin: -6px 0;
    border-radius: 8px;
}
"""


# ==========================================================
# DRAWING CANVAS
# ==========================================================

class DrawingCanvas(QWidget):

    def __init__(self):

        super().__init__()

        self.setFixedSize(280, 280)

        self.image = QImage(
            280,
            280,
            QImage.Format.Format_RGB32
        )

        self.image.fill(QColor("black"))

        self.brush_size = 20
        self.drawing = False
        self.last_point = QPointF()

        self.undo_stack = []

        self.setCursor(
            Qt.CursorShape.CrossCursor
        )

    def paintEvent(self, event):

        painter = QPainter(self)

        painter.drawImage(
            0,
            0,
            self.image
        )

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.undo_stack.append(
                self.image.copy()
            )

            self.drawing = True

            self.last_point = event.position()

            painter = QPainter(self.image)

            painter.setRenderHint(
                QPainter.RenderHint.Antialiasing
            )

            painter.setPen(
                Qt.PenStyle.NoPen
            )

            painter.setBrush(
                QColor("white")
            )

            radius = self.brush_size / 2

            painter.drawEllipse(
                self.last_point,
                radius,
                radius
            )

            painter.end()

            self.update()

    def mouseMoveEvent(self, event):

        if self.drawing:

            current_point = event.position()

            painter = QPainter(self.image)

            painter.setRenderHint(
                QPainter.RenderHint.Antialiasing
            )

            pen = QPen(
                QColor("white"),
                self.brush_size,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin
            )

            painter.setPen(pen)

            painter.drawLine(
                self.last_point,
                current_point
            )

            painter.end()

            self.last_point = current_point

            self.update()

    def mouseReleaseEvent(self, event):

        self.drawing = False

    def set_brush_size(self, size):

        self.brush_size = size

    def clear_canvas(self):

        self.image.fill(QColor("black"))

        self.undo_stack.clear()

        self.update()

    def undo(self):

        if self.undo_stack:

            self.image = self.undo_stack.pop()

            self.update()

    def get_pil_image(self):

        byte_array = QByteArray()

        buffer = QBuffer(byte_array)

        buffer.open(
            QIODevice.OpenModeFlag.WriteOnly
        )

        self.image.save(
            buffer,
            "PNG"
        )

        buffer.close()

        with Image.open(
            io.BytesIO(bytes(byte_array))
        ) as image:

            return image.convert("RGB")


# ==========================================================
# MODEL RESULT CARD
# ==========================================================

class ModelResultCard(QFrame):

    def __init__(self, name, accuracy):

        super().__init__()

        self.setObjectName("Card")

        layout = QVBoxLayout(self)

        layout.setContentsMargins(
            16, 16, 16, 16
        )

        layout.setSpacing(8)

        title = QLabel(name)

        title.setObjectName("SectionTitle")

        title.setWordWrap(True)

        layout.addWidget(title)

        accuracy_label = QLabel(
            f"Test Accuracy: {accuracy:.2f}%"
        )

        accuracy_label.setObjectName("Subtitle")

        layout.addWidget(accuracy_label)

        self.digit_label = QLabel("—")

        self.digit_label.setObjectName("Digit")

        self.digit_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.digit_label)

        self.confidence_label = QLabel(
            "Confidence: —"
        )

        self.confidence_label.setObjectName(
            "Confidence"
        )

        self.confidence_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.confidence_label)

        self.time_label = QLabel(
            "Inference Time: —"
        )

        self.time_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.time_label)

        layout.addSpacing(8)

        layout.addWidget(
            QLabel("Class Probabilities")
        )

        self.bars = []
        self.probability_labels = []

        for digit in range(10):

            row = QHBoxLayout()

            digit_label = QLabel(str(digit))
            digit_label.setFixedWidth(15)

            bar = QProgressBar()

            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setTextVisible(False)

            probability_label = QLabel("0.00%")

            probability_label.setFixedWidth(65)

            probability_label.setAlignment(
                Qt.AlignmentFlag.AlignRight
            )

            row.addWidget(digit_label)
            row.addWidget(bar, 1)
            row.addWidget(probability_label)

            layout.addLayout(row)

            self.bars.append(bar)

            self.probability_labels.append(
                probability_label
            )

        self.note = QLabel("Waiting for prediction")

        self.note.setWordWrap(True)

        self.note.setObjectName("Subtitle")

        layout.addWidget(self.note)

    def update_result(self, result):

        digit = result["predicted_digit"]

        confidence = result["confidence"]

        self.digit_label.setText(str(digit))

        self.confidence_label.setText(
            f"Confidence: {confidence * 100:.2f}%"
        )

        self.time_label.setText(
            "Inference: "
            f"{result['inference_time_ms']:.2f} ms"
        )

        for index in range(10):

            probability = result["probabilities"][index]

            self.bars[index].setValue(
                round(probability * 10000)
            )

            self.probability_labels[index].setText(
                f"{probability * 100:.2f}%"
            )

            color = (
                "#34D399"
                if index == digit
                else "#38BDF8"
            )

            self.bars[index].setStyleSheet(
                "QProgressBar::chunk {"
                f"background-color: {color};"
                "border-radius: 4px;"
                "}"
            )

        if result["probability_prediction_agreement"]:

            self.note.setText(
                "Prediction completed"
            )

        else:

            self.note.setText(
                "SVM predicted class differs from "
                "the highest probability class."
            )

    def reset_result(self):

        self.digit_label.setText("—")

        self.confidence_label.setText(
            "Confidence: —"
        )

        self.time_label.setText(
            "Inference Time: —"
        )

        self.note.setText(
            "Waiting for prediction"
        )

        for bar, label in zip(
            self.bars,
            self.probability_labels
        ):

            bar.setValue(0)

            label.setText("0.00%")


# ==========================================================
# MAIN USER INTERFACE
# ==========================================================

class MainWindow(QMainWindow):

    def __init__(self, engine):

        super().__init__()

        self.engine = engine

        self.uploaded_image = None

        self.last_result = None

        self.history = []

        self.setWindowTitle(
            "MNIST Classification AI"
        )

        self.resize(1450, 900)

        self.build_interface()

    # ======================================================
    # BUILD MAIN INTERFACE
    # ======================================================

    def build_interface(self):

        central = QWidget()

        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        main_layout.setContentsMargins(
            22, 18, 22, 18
        )

        main_layout.setSpacing(14)

        # Header

        header = QHBoxLayout()

        title_layout = QVBoxLayout()

        title = QLabel(
            "MNIST Classification AI"
        )

        title.setObjectName("Title")

        subtitle = QLabel(
            "Handwritten Digit Recognition "
            "| Three Model Comparison"
        )

        subtitle.setObjectName("Subtitle")

        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        header.addLayout(title_layout)

        header.addStretch()

        device_label = QLabel(
            f"DEVICE: {str(self.engine.device).upper()}"
            "  |  3 MODELS LOADED"
        )

        device_label.setStyleSheet(
            "color: #34D399; font-weight: bold;"
        )

        header.addWidget(device_label)

        main_layout.addLayout(header)

        # Scrollable content

        scroll = QScrollArea()

        scroll.setWidgetResizable(True)

        content = QWidget()

        scroll.setWidget(content)

        main_layout.addWidget(scroll, 1)

        content_layout = QVBoxLayout(content)

        content_layout.setSpacing(14)

        body = QHBoxLayout()

        body.setSpacing(14)

        body.addWidget(
            self.create_input_panel()
        )

        body.addWidget(
            self.create_results_panel(),
            1
        )

        content_layout.addLayout(body)

        content_layout.addWidget(
            self.create_history_panel()
        )

        content_layout.addStretch()

        self.status_label = QLabel(
            "System Ready — Draw or upload a digit."
        )

        self.status_label.setObjectName("Subtitle")

        main_layout.addWidget(self.status_label)

    # ======================================================
    # INPUT PANEL
    # ======================================================

    def create_input_panel(self):

        panel = QFrame()

        panel.setObjectName("Card")

        panel.setFixedWidth(350)

        layout = QVBoxLayout(panel)

        layout.setSpacing(12)

        title = QLabel("Digit Input")

        title.setObjectName("SectionTitle")

        layout.addWidget(title)

        self.tabs = QTabWidget()

        self.tabs.addTab(
            self.create_drawing_tab(),
            "Draw Digit"
        )

        self.tabs.addTab(
            self.create_upload_tab(),
            "Upload Image"
        )

        layout.addWidget(self.tabs)

        self.tabs.currentChanged.connect(
            self.reset_predictions
        )

        self.classify_button = QPushButton(
            "Classify Digit"
        )

        self.classify_button.setObjectName(
            "PrimaryButton"
        )

        self.classify_button.clicked.connect(
            self.classify_digit
        )

        layout.addWidget(self.classify_button)

        preview_title = QLabel(
            "Preprocessed Image"
        )

        preview_title.setObjectName(
            "SectionTitle"
        )

        layout.addWidget(preview_title)

        previews = QHBoxLayout()

        self.mnist_preview = self.create_preview(
            112
        )

        self.model_preview = self.create_preview(
            112
        )

        for preview, name in [
            (self.mnist_preview, "28 × 28 MNIST"),
            (self.model_preview, "64 × 64 RGB")
        ]:

            column = QVBoxLayout()

            column.addWidget(
                preview,
                alignment=Qt.AlignmentFlag.AlignCenter
            )

            caption = QLabel(name)

            caption.setAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            column.addWidget(caption)

            previews.addLayout(column)

        layout.addLayout(previews)

        self.preprocessing_label = QLabel(
            "Preprocessing Time: —"
        )

        self.preprocessing_label.setObjectName(
            "Subtitle"
        )

        layout.addWidget(
            self.preprocessing_label
        )

        layout.addStretch()

        return panel

    # ======================================================
    # DRAWING TAB
    # ======================================================

    def create_drawing_tab(self):

        widget = QWidget()

        layout = QVBoxLayout(widget)

        instruction = QLabel(
            "Draw a single digit from 0 to 9"
        )

        instruction.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(instruction)

        self.canvas = DrawingCanvas()

        layout.addWidget(
            self.canvas,
            alignment=Qt.AlignmentFlag.AlignCenter
        )

        brush_row = QHBoxLayout()

        brush_row.addWidget(
            QLabel("Brush")
        )

        slider = QSlider(
            Qt.Orientation.Horizontal
        )

        slider.setRange(5, 35)

        slider.setValue(20)

        slider.valueChanged.connect(
            self.canvas.set_brush_size
        )

        self.brush_label = QLabel("20")

        slider.valueChanged.connect(
            lambda value: self.brush_label.setText(
                str(value)
            )
        )

        brush_row.addWidget(slider)

        brush_row.addWidget(
            self.brush_label
        )

        layout.addLayout(brush_row)

        buttons = QHBoxLayout()

        undo_button = QPushButton("Undo")

        undo_button.clicked.connect(
            self.undo_drawing
        )

        clear_button = QPushButton("Clear")

        clear_button.clicked.connect(
            self.clear_drawing
        )

        buttons.addWidget(undo_button)
        buttons.addWidget(clear_button)

        layout.addLayout(buttons)

        return widget

    # ======================================================
    # UPLOAD TAB
    # ======================================================

    def create_upload_tab(self):

        widget = QWidget()

        layout = QVBoxLayout(widget)

        self.upload_preview = self.create_preview(
            280
        )

        self.upload_preview.setText(
            "No Image Selected"
        )

        layout.addWidget(
            self.upload_preview,
            alignment=Qt.AlignmentFlag.AlignCenter
        )

        self.filename_label = QLabel(
            "PNG, JPG, JPEG, BMP"
        )

        self.filename_label.setWordWrap(True)

        self.filename_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addWidget(self.filename_label)

        upload_button = QPushButton(
            "Browse Image"
        )

        upload_button.clicked.connect(
            self.upload_image
        )

        layout.addWidget(upload_button)

        remove_button = QPushButton(
            "Remove Image"
        )

        remove_button.clicked.connect(
            self.remove_image
        )

        layout.addWidget(remove_button)

        layout.addStretch()

        return widget

    # ======================================================
    # RESULTS PANEL
    # ======================================================

    def create_results_panel(self):

        panel = QWidget()

        layout = QVBoxLayout(panel)

        layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel("Prediction Results")

        title.setObjectName("SectionTitle")

        layout.addWidget(title)

        cards = QGridLayout()

        self.result_cards = {}

        model_information = [
            ("ResNet50 + SVM", 97.19),
            ("ResNet50 End to End", 99.58),
            ("VGG16 End to End", 99.62)
        ]

        for index, (name, accuracy) in enumerate(
            model_information
        ):

            card = ModelResultCard(
                name,
                accuracy
            )

            self.result_cards[name] = card

            cards.addWidget(
                card,
                0,
                index
            )

        layout.addLayout(cards)

        agreement_card = QFrame()

        agreement_card.setObjectName("Card")

        agreement_layout = QVBoxLayout(
            agreement_card
        )

        self.agreement_label = QLabel(
            "Model Agreement: Waiting"
        )

        self.agreement_label.setObjectName(
            "SectionTitle"
        )

        agreement_layout.addWidget(
            self.agreement_label
        )

        self.agreement_details = QLabel(
            "Classify a digit to compare the models."
        )

        agreement_layout.addWidget(
            self.agreement_details
        )

        layout.addWidget(agreement_card)

        export_button = QPushButton(
            "Export Current Prediction"
        )

        export_button.clicked.connect(
            self.export_prediction
        )

        layout.addWidget(export_button)

        layout.addStretch()

        return panel

    # ======================================================
    # HISTORY PANEL
    # ======================================================

    def create_history_panel(self):

        panel = QFrame()

        panel.setObjectName("Card")

        layout = QVBoxLayout(panel)

        title = QLabel("Prediction History")

        title.setObjectName("SectionTitle")

        layout.addWidget(title)

        self.history_table = QTableWidget()

        self.history_table.setColumnCount(6)

        self.history_table.setHorizontalHeaderLabels([
            "Time",
            "Input",
            "SVM",
            "ResNet50",
            "VGG16",
            "Agreement"
        ])

        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.history_table.setAlternatingRowColors(
            True
        )

        self.history_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.history_table.setMinimumHeight(180)

        layout.addWidget(self.history_table)

        buttons = QHBoxLayout()

        export_button = QPushButton(
            "Export History"
        )

        export_button.clicked.connect(
            self.export_history
        )

        clear_button = QPushButton(
            "Clear History"
        )

        clear_button.clicked.connect(
            self.clear_history
        )

        buttons.addStretch()

        buttons.addWidget(export_button)
        buttons.addWidget(clear_button)

        layout.addLayout(buttons)

        return panel

    # ======================================================
    # IMAGE PREVIEW UTILITIES
    # ======================================================

    def create_preview(self, size):

        label = QLabel()

        label.setFixedSize(size, size)

        label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        label.setStyleSheet(
            "background-color: #000000;"
            "border: 1px solid #334155;"
            "border-radius: 5px;"
            "color: #94A3B8;"
        )

        return label

    def show_image(self, image, label):

        buffer = io.BytesIO()

        image.save(buffer, format="PNG")

        pixmap = QPixmap()

        pixmap.loadFromData(
            buffer.getvalue()
        )

        scaled = pixmap.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

        label.setPixmap(scaled)

    # ======================================================
    # DRAWING OPERATIONS
    # ======================================================

    def clear_drawing(self):

        self.canvas.clear_canvas()

        self.reset_predictions()

    def undo_drawing(self):

        self.canvas.undo()

        self.reset_predictions()

    # ======================================================
    # IMAGE UPLOAD
    # ======================================================

    def upload_image(self):

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Handwritten Digit",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )

        if not path:

            return

        try:

            with Image.open(path) as image:

                self.uploaded_image = (
                    ImageOps.exif_transpose(image)
                    .copy()
                )

            self.show_image(
                self.uploaded_image,
                self.upload_preview
            )

            self.filename_label.setText(
                Path(path).name
            )

            self.reset_predictions()

            self.status_label.setText(
                "Image loaded successfully."
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Image Error",
                str(error)
            )

    def remove_image(self):

        self.uploaded_image = None

        self.upload_preview.clear()

        self.upload_preview.setText(
            "No Image Selected"
        )

        self.filename_label.setText(
            "PNG, JPG, JPEG, BMP"
        )

        self.reset_predictions()

    # ======================================================
    # RESET PREDICTIONS
    # ======================================================

    def reset_predictions(self, *args):

        self.last_result = None

        for card in self.result_cards.values():

            card.reset_result()

        self.mnist_preview.clear()
        self.model_preview.clear()

        self.preprocessing_label.setText(
            "Preprocessing Time: —"
        )

        self.agreement_label.setText(
            "Model Agreement: Waiting"
        )

        self.agreement_label.setStyleSheet("")

        self.agreement_details.setText(
            "Classify a digit to compare the models."
        )

    # ======================================================
    # CLASSIFY DIGIT
    # ======================================================

    def classify_digit(self):

        self.reset_predictions()

        if self.tabs.currentIndex() == 0:

            source = self.canvas.get_pil_image()

            input_type = "Drawing"

        else:

            if self.uploaded_image is None:

                QMessageBox.warning(
                    self,
                    "Missing Image",
                    "Please upload an image first."
                )

                return

            source = self.uploaded_image

            input_type = "Uploaded Image"

        self.classify_button.setEnabled(False)

        self.status_label.setText(
            "Classifying digit..."
        )

        QApplication.processEvents()

        try:

            result = self.engine.predict_image(
                source
            )

            self.last_result = result

            self.last_input_type = input_type

            processed = result["preprocessing"]

            self.show_image(
                processed["mnist_image"],
                self.mnist_preview
            )

            self.show_image(
                processed["model_image"],
                self.model_preview
            )

            self.preprocessing_label.setText(
                "Preprocessing: "
                f"{result['preprocessing_time_ms']:.2f} ms"
            )

            for prediction in result["predictions"]:

                model_name = prediction["model"]

                self.result_cards[
                    model_name
                ].update_result(prediction)

            digits = result["predicted_digits"]

            if result["model_agreement"]:

                self.agreement_label.setText(
                    "All Three Models Agree"
                )

                self.agreement_label.setStyleSheet(
                    "color: #34D399;"
                    "font-size: 18px;"
                    "font-weight: bold;"
                )

                self.agreement_details.setText(
                    f"All models predicted digit {digits[0]}."
                )

            else:

                self.agreement_label.setText(
                    "Models Disagree"
                )

                self.agreement_label.setStyleSheet(
                    "color: #FBBF24;"
                    "font-size: 18px;"
                    "font-weight: bold;"
                )

                self.agreement_details.setText(
                    f"SVM: {digits[0]}  |  "
                    f"ResNet50: {digits[1]}  |  "
                    f"VGG16: {digits[2]}"
                )

            self.add_history(
                result,
                input_type
            )

            self.status_label.setText(
                "Prediction completed successfully."
            )

        except Exception as error:

            self.reset_predictions()

            self.status_label.setText(
                "Prediction failed."
            )

            QMessageBox.warning(
                self,
                "Prediction Error",
                str(error)
            )

        finally:

            self.classify_button.setEnabled(True)

    # ======================================================
    # PREDICTION HISTORY
    # ======================================================

    def add_history(self, result, input_type):

        digits = result["predicted_digits"]

        entry = {
            "Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Input": input_type,
            "SVM": digits[0],
            "ResNet50": digits[1],
            "VGG16": digits[2],
            "Agreement": (
                "Yes"
                if result["model_agreement"]
                else "No"
            )
        }

        self.history.append(entry)

        row = self.history_table.rowCount()

        self.history_table.insertRow(row)

        for column, value in enumerate(
            entry.values()
        ):

            item = QTableWidgetItem(str(value))

            item.setTextAlignment(
                Qt.AlignmentFlag.AlignCenter
            )

            self.history_table.setItem(
                row,
                column,
                item
            )

        self.history_table.scrollToBottom()

    def clear_history(self):

        self.history.clear()

        self.history_table.setRowCount(0)

        self.status_label.setText(
            "Prediction history cleared."
        )

    # ======================================================
    # EXPORT CURRENT PREDICTION
    # ======================================================

    def export_prediction(self):

        if self.last_result is None:

            QMessageBox.warning(
                self,
                "No Prediction",
                "Classify a digit first."
            )

            return

        timestamp = datetime.now().strftime(
            "%Y%m%d %H%M%S %f"
        )

        folder = OUTPUT_DIR / timestamp

        try:

            folder.mkdir(
                parents=True,
                exist_ok=True
            )

            rows = []

            for prediction in self.last_result["predictions"]:

                row = {
                    "Model": prediction["model"],
                    "Input Type": self.last_input_type,
                    "Predicted Digit":
                        prediction["predicted_digit"],
                    "Confidence":
                        prediction["confidence"],
                    "Inference Time MS":
                        prediction["inference_time_ms"],
                    "Preprocessing Time MS":
                        self.last_result["preprocessing_time_ms"]
                }

                for digit in range(10):

                    row[f"Probability {digit}"] = (
                        prediction["probabilities"][digit]
                    )

                rows.append(row)

            pd.DataFrame(rows).to_csv(
                folder / "Prediction Results.csv",
                index=False
            )

            processed = self.last_result["preprocessing"]

            processed["original"].save(
                folder / "Original Image.png"
            )

            processed["mnist_image"].save(
                folder / "MNIST Image.png"
            )

            processed["model_image"].save(
                folder / "Model Input.png"
            )

            QMessageBox.information(
                self,
                "Export Completed",
                f"Results saved to:\n{folder}"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Export Error",
                str(error)
            )

    # ======================================================
    # EXPORT HISTORY
    # ======================================================

    def export_history(self):

        if not self.history:

            QMessageBox.warning(
                self,
                "Empty History",
                "No predictions to export."
            )

            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Prediction History",
            str(
                OUTPUT_DIR / "Prediction History.csv"
            ),
            "CSV Files (*.csv)"
        )

        if path:

            if not path.lower().endswith(".csv"):

                path += ".csv"

            try:

                pd.DataFrame(self.history).to_csv(
                    path,
                    index=False
                )

                self.status_label.setText(
                    "History exported successfully."
                )

            except Exception as error:

                QMessageBox.critical(
                    self,
                    "Export Error",
                    str(error)
                )


# ==========================================================
# RUN APPLICATION
# ==========================================================

def run_application():

    app = QApplication(sys.argv)

    app.setStyle("Fusion")

    app.setStyleSheet(STYLE)

    try:

        engine = PredictionEngine()

        engine.load_models()

        engine.warmup()

    except Exception as error:

        QMessageBox.critical(
            None,
            "Model Loading Error",
            str(error)
        )

        return 1

    window = MainWindow(engine)

    window.showMaximized()

    return app.exec()


if __name__ == "__main__":

    sys.exit(run_application())
