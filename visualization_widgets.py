"""
Visualization Widgets for Educational Display

Custom PyQt6 widgets for displaying feature maps, probability charts,
and detection information cards.
"""

import numpy as np
from PyQt6.QtWidgets import (QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                              QSizePolicy, QFrame)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QFont
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


class FeatureMapWidget(QWidget):
    """Widget to display convolutional layer feature maps."""

    def __init__(self, title: str = "Feature Map"):
        super().__init__()
        self.title = title
        self.current_feature_map = None

        # Setup UI
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)

        # Title
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-weight: bold; color: #FFFFFF;")
        layout.addWidget(self.title_label)

        # Feature map display
        self.image_label = QLabel()
        self.image_label.setMinimumSize(150, 150)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #1E1E1E; border: 1px solid #444;")
        self.image_label.setScaledContents(False)
        layout.addWidget(self.image_label, 1)  # Add stretch factor

        self.setLayout(layout)

        # Make widget resizable
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def update_feature_map(self, feature_map: np.ndarray):
        """
        Update the displayed feature map.

        Args:
            feature_map: Numpy array (H, W, 3) BGR format
        """
        if feature_map is None:
            self.image_label.setText("No data")
            return

        self.current_feature_map = feature_map

        # Resize for display - use dynamic size based on label size
        h, w = feature_map.shape[:2]

        # Get the actual available size of the label
        label_size = self.image_label.size()
        display_size = min(label_size.width(), label_size.height())

        # Ensure minimum size
        display_size = max(150, display_size)

        if h > 0 and w > 0:
            # Convert BGR to RGB for Qt
            rgb_image = feature_map[..., ::-1].copy()

            # Create QImage
            height, width, channel = rgb_image.shape
            bytes_per_line = 3 * width
            q_image = QImage(rgb_image.data, width, height,
                            bytes_per_line, QImage.Format.Format_RGB888)

            # Scale to display size
            pixmap = QPixmap.fromImage(q_image)
            pixmap = pixmap.scaled(display_size, display_size,
                                  Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation)

            self.image_label.setPixmap(pixmap)


class ProbabilityBarChart(FigureCanvasQTAgg):
    """Matplotlib widget for displaying class probability bars."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(5, 4), facecolor='#2B2B2B')
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

        # Style the plot
        self.ax.set_facecolor('#2B2B2B')
        self.ax.tick_params(colors='white', labelsize=8)
        self.ax.spines['bottom'].set_color('white')
        self.ax.spines['left'].set_color('white')
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)

        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                          QSizePolicy.Policy.Expanding)

        # For delayed updates
        self.last_update_time = 0
        self.update_delay = 0.5  # 500ms delay
        self.pending_probs = None

    def update_probabilities(self, class_probs: dict):
        """
        Update the bar chart with class probabilities.
        Updates are throttled to avoid rapid flickering.

        Args:
            class_probs: Dictionary mapping class names to probabilities
        """
        import time
        current_time = time.time()

        # Store the latest probabilities
        self.pending_probs = class_probs

        # Only update if enough time has passed
        if current_time - self.last_update_time < self.update_delay:
            return

        self.last_update_time = current_time
        self._draw_chart(class_probs)

    def _draw_chart(self, class_probs: dict):
        """Actually draw the chart."""
        self.ax.clear()

        if not class_probs:
            self.ax.text(0.5, 0.5, 'No detections',
                        ha='center', va='center',
                        color='white', fontsize=12,
                        transform=self.ax.transAxes)
            self.draw()
            return

        # Sort by probability (already sorted from detector)
        classes = list(class_probs.keys())
        probs = list(class_probs.values())

        # Create VERTICAL bar chart
        x_pos = np.arange(len(classes))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(classes)))

        bars = self.ax.bar(x_pos, probs, color=colors)

        # Styling
        self.ax.set_xticks(x_pos)
        self.ax.set_xticklabels(classes, fontsize=9, color='white', rotation=45, ha='right')
        self.ax.set_ylabel('Confidence', color='white', fontsize=10)
        self.ax.set_ylim(0, 1.0)
        self.ax.set_facecolor('#2B2B2B')
        self.ax.tick_params(colors='white', labelsize=8)
        self.ax.spines['bottom'].set_color('white')
        self.ax.spines['left'].set_color('white')
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)

        # Add value labels on top of bars
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            self.ax.text(i, prob + 0.02, f'{prob:.2f}',
                        ha='center', color='white', fontsize=8)

        self.fig.tight_layout()
        self.draw()


class DetectionCard(QFrame):
    """Card widget displaying information about a single detection."""

    def __init__(self, detection_num: int, class_name: str,
                 confidence: float, bbox: list):
        super().__init__()

        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setStyleSheet("""
            DetectionCard {
                background-color: #2B2B2B;
                border: 1px solid #444;
                border-radius: 5px;
                padding: 8px;
            }
        """)

        layout = QVBoxLayout()
        layout.setSpacing(4)

        # Title
        title = QLabel(f"Detection {detection_num}")
        title.setStyleSheet("color: #00AAFF; font-weight: bold; font-size: 11px;")
        layout.addWidget(title)

        # Class name
        class_label = QLabel(f"Class: {class_name}")
        class_label.setStyleSheet("color: #FFFFFF; font-size: 10px;")
        layout.addWidget(class_label)

        # Confidence
        conf_label = QLabel(f"Confidence: {confidence:.2f}")
        conf_label.setStyleSheet("color: #AAAAAA; font-size: 9px;")
        layout.addWidget(conf_label)

        # Bounding box
        if len(bbox) >= 4:
            bbox_text = f"BBox: ({int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])})"
        else:
            bbox_text = "BBox: N/A"
        bbox_label = QLabel(bbox_text)
        bbox_label.setStyleSheet("color: #888888; font-size: 8px;")
        bbox_label.setWordWrap(True)
        layout.addWidget(bbox_label)

        self.setLayout(layout)
        self.setMaximumWidth(180)
        self.setMinimumHeight(100)


class DetectionCardsContainer(QWidget):
    """Container widget for displaying multiple detection cards."""

    def __init__(self):
        super().__init__()
        self.layout = QHBoxLayout()
        self.layout.setSpacing(10)
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.setLayout(self.layout)

        # Set style
        self.setStyleSheet("background-color: #1E1E1E;")

    def update_detections(self, detections: list):
        """
        Update the detection cards based on current detections.

        Args:
            detections: List of detection dictionaries
        """
        # Clear existing cards
        while self.layout.count():
            child = self.layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        # Create new cards
        if not detections:
            # Show "No detections" message
            no_det_label = QLabel("No objects detected")
            no_det_label.setStyleSheet("color: #888888; font-size: 12px; padding: 20px;")
            no_det_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.layout.addWidget(no_det_label)
            return

        # Limit to first 5 detections to avoid overcrowding
        for i, det in enumerate(detections[:5]):
            card = DetectionCard(
                detection_num=i + 1,
                class_name=det['class_name'],
                confidence=det['confidence'],
                bbox=det['bbox']
            )
            self.layout.addWidget(card)

        # Add stretch to left-align cards
        self.layout.addStretch()
