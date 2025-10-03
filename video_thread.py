"""
Video Thread for Webcam Processing

This module handles webcam capture and YOLO inference in a separate thread
to avoid blocking the PyQt6 UI.
"""

import cv2
import time
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from typing import List, Dict
from yolo_detector import YOLODetector


class VideoThread(QThread):
    """QThread for processing webcam frames with YOLO detection."""

    # Signals to emit data back to the main thread
    frame_ready = pyqtSignal(np.ndarray)  # Annotated frame
    detections_ready = pyqtSignal(list)  # List of detections
    feature_maps_ready = pyqtSignal(dict)  # Feature maps for visualization
    fps_update = pyqtSignal(float)  # FPS counter
    error_occurred = pyqtSignal(str)  # Error messages

    def __init__(self, camera_index: int = 0):
        """
        Initialize video thread.

        Args:
            camera_index: OpenCV camera index (default: 0 for primary webcam)
        """
        super().__init__()
        self.camera_index = camera_index
        self.running = False
        self.capture = None
        self.detector = None
        self.frame_count = 0
        self.start_time = None
        self.target_fps = 30
        self.frame_width = 640
        self.frame_height = 640

    def run(self):
        """Main thread loop for video capture and processing."""
        # Initialize webcam
        self.capture = cv2.VideoCapture(self.camera_index)

        if not self.capture.isOpened():
            self.error_occurred.emit("Failed to open webcam")
            return

        # Set camera properties for better performance
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.capture.set(cv2.CAP_PROP_FPS, self.target_fps)

        # Initialize YOLO detector
        try:
            self.detector = YOLODetector()
        except Exception as e:
            self.error_occurred.emit(f"Failed to load YOLO model: {str(e)}")
            return

        self.running = True
        self.start_time = time.time()
        self.frame_count = 0

        frame_time = 1.0 / self.target_fps

        while self.running:
            loop_start = time.time()

            # Read frame from webcam
            ret, frame = self.capture.read()

            if not ret:
                self.error_occurred.emit("Failed to read frame from webcam")
                break

            # Resize frame if needed
            if frame.shape[0] != self.frame_height or frame.shape[1] != self.frame_width:
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))

            try:
                # Run YOLO detection
                annotated_frame, detections = self.detector.detect(frame)

                # Emit results
                self.frame_ready.emit(annotated_frame)
                self.detections_ready.emit(detections)

                # Emit feature maps (pass indices)
                feature_maps = {}
                for i in range(10):  # Try to get up to 10 layers
                    fm = self.detector.get_feature_map(i)
                    if fm is not None:
                        feature_maps[i] = fm
                self.feature_maps_ready.emit(feature_maps)

                # Calculate and emit FPS
                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed > 0:
                    fps = self.frame_count / elapsed
                    self.fps_update.emit(fps)

            except Exception as e:
                self.error_occurred.emit(f"Detection error: {str(e)}")

            # Frame rate control
            loop_elapsed = time.time() - loop_start
            sleep_time = frame_time - loop_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        # Cleanup
        self.cleanup()

    def stop(self):
        """Stop the video thread."""
        self.running = False

    def set_confidence_threshold(self, threshold: float):
        """Update YOLO confidence threshold."""
        if self.detector:
            self.detector.set_confidence_threshold(threshold)

    def cleanup(self):
        """Release resources."""
        if self.capture:
            self.capture.release()
        if self.detector:
            self.detector.cleanup()

    def save_frame(self, frame: np.ndarray, filepath: str):
        """
        Save a frame to disk.

        Args:
            frame: Frame to save
            filepath: Output file path
        """
        try:
            cv2.imwrite(filepath, frame)
        except Exception as e:
            self.error_occurred.emit(f"Failed to save frame: {str(e)}")
