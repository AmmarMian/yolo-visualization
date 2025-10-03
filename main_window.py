"""
Main Window for Educational YOLO Detection App

This module defines the main application window with split layout:
- Left: Webcam feed with detection overlays
- Right: Educational visualizations (feature maps, probabilities, detection cards)
"""

import cv2
import numpy as np
from datetime import datetime
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                              QPushButton, QLabel, QSlider, QSplitter,
                              QMessageBox, QFileDialog, QGroupBox, QScrollArea)
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QAction

from video_thread import VideoThread
from visualization_widgets import (FeatureMapWidget, ProbabilityBarChart,
                                   DetectionCardsContainer)
from yolo_detector import YOLODetector


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Educational YOLO Object Detection")
        self.setGeometry(100, 100, 1400, 800)

        # State variables
        self.video_thread = None
        self.is_running = False
        self.current_frame = None
        self.current_detections = []
        self.feature_maps_cache = {}

        # Apply dark theme
        self.apply_dark_theme()

        # Setup UI
        self.setup_ui()

    def apply_dark_theme(self):
        """Apply dark mode styling to the application."""
        dark_stylesheet = """
            QMainWindow {
                background-color: #1E1E1E;
            }
            QWidget {
                background-color: #1E1E1E;
                color: #FFFFFF;
            }
            QPushButton {
                background-color: #0078D4;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1084D8;
            }
            QPushButton:pressed {
                background-color: #006ABC;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #AAAAAA;
            }
            QSlider::groove:horizontal {
                border: 1px solid #444;
                height: 6px;
                background: #2B2B2B;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #0078D4;
                border: 1px solid #0078D4;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QLabel {
                color: #FFFFFF;
            }
            QGroupBox {
                border: 1px solid #444;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                color: #FFFFFF;
            }
            QGroupBox::title {
                color: #00AAFF;
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """
        self.setStyleSheet(dark_stylesheet)

    def setup_ui(self):
        """Setup the main UI layout."""
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main horizontal splitter (50-50 split)
        main_layout = QHBoxLayout(central_widget)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left side: Webcam feed
        left_widget = self.create_left_panel()
        splitter.addWidget(left_widget)

        # Right side: Visualizations
        right_widget = self.create_right_panel()
        splitter.addWidget(right_widget)

        # Set equal sizes
        splitter.setSizes([700, 700])

        main_layout.addWidget(splitter)

        # Create menu bar
        self.create_menu_bar()

    def create_left_panel(self) -> QWidget:
        """Create the left panel with webcam feed and controls."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Webcam display
        self.webcam_label = QLabel()
        self.webcam_label.setMinimumSize(640, 480)
        self.webcam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.webcam_label.setStyleSheet("background-color: #000000; border: 2px solid #444;")
        self.webcam_label.setScaledContents(False)
        self.webcam_label.setText("Webcam feed will appear here")
        layout.addWidget(self.webcam_label)

        # Controls
        controls_layout = QHBoxLayout()

        self.start_button = QPushButton("Start Webcam")
        self.start_button.clicked.connect(self.toggle_webcam)
        controls_layout.addWidget(self.start_button)

        self.save_button = QPushButton("Save Frame")
        self.save_button.clicked.connect(self.save_current_frame)
        self.save_button.setEnabled(False)
        controls_layout.addWidget(self.save_button)

        # FPS display
        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setStyleSheet("color: #00FF00; font-weight: bold;")
        controls_layout.addWidget(self.fps_label)

        controls_layout.addStretch()
        layout.addLayout(controls_layout)

        # Confidence threshold slider
        conf_group = QGroupBox("Confidence Threshold")
        conf_layout = QVBoxLayout()

        conf_slider_layout = QHBoxLayout()
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setMinimum(0)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(25)
        self.conf_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.conf_slider.setTickInterval(10)
        self.conf_slider.valueChanged.connect(self.on_confidence_changed)
        conf_slider_layout.addWidget(self.conf_slider)

        self.conf_value_label = QLabel("0.25")
        self.conf_value_label.setMinimumWidth(40)
        conf_slider_layout.addWidget(self.conf_value_label)

        conf_layout.addLayout(conf_slider_layout)
        conf_group.setLayout(conf_layout)
        layout.addWidget(conf_group)

        return panel

    def create_right_panel(self) -> QWidget:
        """Create the right panel with educational visualizations."""
        # Use a vertical splitter to make sections resizable
        right_splitter = QSplitter(Qt.Orientation.Vertical)

        # Top section: Feature maps in 2x2 grid
        feature_group = QGroupBox("Convolutional Layer Features")
        feature_layout = QVBoxLayout()

        # First row - two feature maps
        feature_row1 = QHBoxLayout()

        # Feature map 1
        feature1_container = QVBoxLayout()
        self.layer1_label = QLabel("Layer 0")
        self.layer1_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        feature1_container.addWidget(self.layer1_label)

        self.layer1_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer1_slider.setMinimum(0)
        self.layer1_slider.setMaximum(9)
        self.layer1_slider.setValue(0)
        self.layer1_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.layer1_slider.valueChanged.connect(lambda: self.on_layer_changed(0))
        feature1_container.addWidget(self.layer1_slider)

        self.feature_map1 = FeatureMapWidget("Feature Map 1")
        feature1_container.addWidget(self.feature_map1)
        feature_row1.addLayout(feature1_container)

        # Feature map 2
        feature2_container = QVBoxLayout()
        self.layer2_label = QLabel("Layer 3")
        self.layer2_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        feature2_container.addWidget(self.layer2_label)

        self.layer2_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer2_slider.setMinimum(0)
        self.layer2_slider.setMaximum(9)
        self.layer2_slider.setValue(3)
        self.layer2_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.layer2_slider.valueChanged.connect(lambda: self.on_layer_changed(1))
        feature2_container.addWidget(self.layer2_slider)

        self.feature_map2 = FeatureMapWidget("Feature Map 2")
        feature2_container.addWidget(self.feature_map2)
        feature_row1.addLayout(feature2_container)

        feature_layout.addLayout(feature_row1)

        # Second row - two more feature maps
        feature_row2 = QHBoxLayout()

        # Feature map 3
        feature3_container = QVBoxLayout()
        self.layer3_label = QLabel("Layer 6")
        self.layer3_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        feature3_container.addWidget(self.layer3_label)

        self.layer3_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer3_slider.setMinimum(0)
        self.layer3_slider.setMaximum(9)
        self.layer3_slider.setValue(6)
        self.layer3_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.layer3_slider.valueChanged.connect(lambda: self.on_layer_changed(2))
        feature3_container.addWidget(self.layer3_slider)

        self.feature_map3 = FeatureMapWidget("Feature Map 3")
        feature3_container.addWidget(self.feature_map3)
        feature_row2.addLayout(feature3_container)

        # Feature map 4
        feature4_container = QVBoxLayout()
        self.layer4_label = QLabel("Layer 9")
        self.layer4_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        feature4_container.addWidget(self.layer4_label)

        self.layer4_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer4_slider.setMinimum(0)
        self.layer4_slider.setMaximum(9)
        self.layer4_slider.setValue(9)
        self.layer4_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.layer4_slider.valueChanged.connect(lambda: self.on_layer_changed(3))
        feature4_container.addWidget(self.layer4_slider)

        self.feature_map4 = FeatureMapWidget("Feature Map 4")
        feature4_container.addWidget(self.feature_map4)
        feature_row2.addLayout(feature4_container)

        feature_layout.addLayout(feature_row2)

        feature_group.setLayout(feature_layout)
        right_splitter.addWidget(feature_group)

        # Bottom section: Class probabilities
        prob_group = QGroupBox("Detection Confidence (Top 10 Classes)")
        prob_layout = QVBoxLayout()
        self.probability_chart = ProbabilityBarChart()
        self.probability_chart.setMinimumHeight(200)
        prob_layout.addWidget(self.probability_chart)
        prob_group.setLayout(prob_layout)
        right_splitter.addWidget(prob_group)

        # Set initial sizes (60% features, 40% probability)
        right_splitter.setSizes([480, 320])

        return right_splitter

    def create_menu_bar(self):
        """Create the menu bar with help option."""
        menubar = self.menuBar()

        # Help menu
        help_menu = menubar.addMenu("Help")

        about_action = QAction("About YOLO", self)
        about_action.triggered.connect(self.show_help_dialog)
        help_menu.addAction(about_action)

    def show_help_dialog(self):
        """Show help dialog with YOLO information."""
        help_text = """
        <h2>Educational YOLO Object Detection</h2>
        <p><b>YOLO (You Only Look Once)</b> is a real-time object detection system.</p>

        <h3>How it works:</h3>
        <ul>
            <li><b>Input:</b> Image is divided into a grid</li>
            <li><b>Convolutional Layers:</b> Extract features at different scales</li>
            <li><b>Detection Head:</b> Predicts bounding boxes and class probabilities</li>
        </ul>

        <h3>Feature Maps:</h3>
        <p>The visualizations show intermediate layer outputs:</p>
        <ul>
            <li><b>Early layers (0-3):</b> Detect edges and simple patterns</li>
            <li><b>Middle layers (4-6):</b> Detect parts and textures</li>
            <li><b>Late layers (7-9):</b> Detect complex object features</li>
        </ul>

        <h3>Controls:</h3>
        <ul>
            <li><b>Start/Stop:</b> Toggle webcam processing</li>
            <li><b>Confidence Threshold:</b> Filter detections by confidence</li>
            <li><b>Layer Sliders:</b> Select which conv layers to visualize</li>
            <li><b>Save Frame:</b> Save current frame with detections</li>
        </ul>
        """

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("About YOLO")
        msg_box.setTextFormat(Qt.TextFormat.RichText)
        msg_box.setText(help_text)
        msg_box.setIcon(QMessageBox.Icon.Information)
        msg_box.exec()

    def toggle_webcam(self):
        """Start or stop the webcam processing."""
        if not self.is_running:
            # Start webcam
            self.video_thread = VideoThread()
            self.video_thread.frame_ready.connect(self.update_webcam_frame)
            self.video_thread.detections_ready.connect(self.update_detections)
            self.video_thread.feature_maps_ready.connect(self.update_feature_maps)
            self.video_thread.fps_update.connect(self.update_fps)
            self.video_thread.error_occurred.connect(self.show_error)

            self.video_thread.start()
            self.is_running = True
            self.start_button.setText("Stop Webcam")
            self.save_button.setEnabled(True)
        else:
            # Stop webcam
            if self.video_thread:
                self.video_thread.stop()
                self.video_thread.wait()
            self.is_running = False
            self.start_button.setText("Start Webcam")
            self.save_button.setEnabled(False)
            self.webcam_label.setText("Webcam stopped")

    @pyqtSlot(np.ndarray)
    def update_webcam_frame(self, frame):
        """Update the webcam display with a new frame."""
        self.current_frame = frame

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create QImage
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        q_image = QImage(rgb_frame.data, w, h, bytes_per_line,
                        QImage.Format.Format_RGB888)

        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.webcam_label.size(),
                                      Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation)
        self.webcam_label.setPixmap(scaled_pixmap)

    @pyqtSlot(list)
    def update_detections(self, detections):
        """Update visualizations with new detections."""
        self.current_detections = detections

        # Update probability chart with delay
        if self.video_thread and self.video_thread.detector:
            class_probs = self.video_thread.detector.get_class_probabilities(detections)
            self.probability_chart.update_probabilities(class_probs)

    @pyqtSlot(dict)
    def update_feature_maps(self, feature_maps):
        """Cache feature maps for visualization."""
        self.feature_maps_cache = feature_maps
        # Update currently displayed layers
        self.on_layer_changed(0)
        self.on_layer_changed(1)
        self.on_layer_changed(2)
        self.on_layer_changed(3)

    @pyqtSlot(float)
    def update_fps(self, fps):
        """Update the FPS display."""
        self.fps_label.setText(f"FPS: {fps:.1f}")

    @pyqtSlot(str)
    def show_error(self, error_message):
        """Display error message to user."""
        QMessageBox.critical(self, "Error", error_message)

    def on_confidence_changed(self, value):
        """Handle confidence threshold slider change."""
        threshold = value / 100.0
        self.conf_value_label.setText(f"{threshold:.2f}")

        if self.video_thread:
            self.video_thread.set_confidence_threshold(threshold)

    def on_layer_changed(self, feature_map_index):
        """Handle layer slider change."""
        if feature_map_index == 0:
            layer_idx = self.layer1_slider.value()
            self.layer1_label.setText(f"Layer {layer_idx}")
            if layer_idx in self.feature_maps_cache:
                self.feature_map1.update_feature_map(self.feature_maps_cache[layer_idx])
        elif feature_map_index == 1:
            layer_idx = self.layer2_slider.value()
            self.layer2_label.setText(f"Layer {layer_idx}")
            if layer_idx in self.feature_maps_cache:
                self.feature_map2.update_feature_map(self.feature_maps_cache[layer_idx])
        elif feature_map_index == 2:
            layer_idx = self.layer3_slider.value()
            self.layer3_label.setText(f"Layer {layer_idx}")
            if layer_idx in self.feature_maps_cache:
                self.feature_map3.update_feature_map(self.feature_maps_cache[layer_idx])
        elif feature_map_index == 3:
            layer_idx = self.layer4_slider.value()
            self.layer4_label.setText(f"Layer {layer_idx}")
            if layer_idx in self.feature_maps_cache:
                self.feature_map4.update_feature_map(self.feature_maps_cache[layer_idx])

    def save_current_frame(self):
        """Save the current frame to disk."""
        if self.current_frame is None:
            QMessageBox.warning(self, "No Frame", "No frame available to save")
            return

        # Generate default filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_filename = f"detection_{timestamp}.jpg"

        # Open file dialog
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Frame",
            default_filename,
            "Images (*.jpg *.png)"
        )

        if filename:
            if self.video_thread:
                self.video_thread.save_frame(self.current_frame, filename)
                QMessageBox.information(self, "Saved", f"Frame saved to {filename}")

    def closeEvent(self, event):
        """Handle window close event."""
        if self.is_running and self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
        event.accept()
