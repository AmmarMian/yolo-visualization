"""
YOLO Detector with Feature Extraction

This module wraps YOLOv8 for object detection and provides hooks to extract
intermediate layer feature maps for educational visualization.
"""

import torch
import numpy as np
from ultralytics import YOLO
from typing import Dict, List, Tuple, Optional
import cv2


class YOLODetector:
    """YOLO model wrapper with feature extraction capabilities."""

    def __init__(self, model_name: str = 'yolov8n.pt', conf_threshold: float = 0.25):
        """
        Initialize YOLO detector.

        Args:
            model_name: YOLOv8 model to load (default: yolov8n.pt for speed)
            conf_threshold: Confidence threshold for detections
        """
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.feature_maps: Dict[int, torch.Tensor] = {}
        self.latest_detections = None
        self.class_names = self.model.names

        # Register hooks for feature extraction
        self._register_hooks()

    def _register_hooks(self):
        """Register forward hooks to extract feature maps from conv layers."""
        self.hooks = []
        self.layer_indices = []

        # Get the model's backbone layers
        if hasattr(self.model.model, 'model'):
            layers = list(self.model.model.model)
        else:
            layers = list(self.model.model)

        # Select layers at different depths for visualization
        # We'll select Conv layers from the backbone
        layer_count = 0
        for idx, layer in enumerate(layers):
            layer_type = type(layer).__name__
            # Target Conv, C2f, or similar convolutional layers
            if 'Conv' in layer_type or 'C2f' in layer_type or 'C3' in layer_type:
                if layer_count < 10:  # Limit to 10 layers for slider
                    hook = layer.register_forward_hook(
                        self._get_hook_fn(layer_count)
                    )
                    self.hooks.append(hook)
                    self.layer_indices.append(idx)
                    layer_count += 1

        print(f"Registered {len(self.hooks)} feature extraction hooks")

    def _get_hook_fn(self, layer_idx: int):
        """Create a hook function for a specific layer."""
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                self.feature_maps[layer_idx] = output.detach()
        return hook

    def set_confidence_threshold(self, threshold: float):
        """Update the confidence threshold."""
        self.conf_threshold = max(0.0, min(1.0, threshold))

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Run YOLO detection on a frame.

        Args:
            frame: Input BGR image from OpenCV

        Returns:
            Tuple of (annotated_frame, detections_list)
            detections_list contains dicts with: class_id, class_name, confidence, bbox
        """
        # Clear previous feature maps
        self.feature_maps.clear()

        # Run inference
        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        # Extract detections
        detections = []
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xywh[0].cpu().numpy()  # x_center, y_center, width, height

                detections.append({
                    'class_id': class_id,
                    'class_name': self.class_names[class_id],
                    'confidence': confidence,
                    'bbox': bbox.tolist(),
                    'xyxy': box.xyxy[0].cpu().numpy().tolist()  # For drawing
                })

            # Get annotated frame
            annotated_frame = result.plot()
        else:
            annotated_frame = frame.copy()

        self.latest_detections = detections
        return annotated_frame, detections

    def get_feature_map(self, layer_idx: int) -> Optional[np.ndarray]:
        """
        Get feature map from a specific layer.

        Args:
            layer_idx: Layer index (0-9)

        Returns:
            Feature map as numpy array or None if not available
        """
        if layer_idx not in self.feature_maps:
            return None

        feature_map = self.feature_maps[layer_idx]

        # feature_map shape: [batch, channels, height, width]
        # Take first batch and aggregate channels
        if len(feature_map.shape) == 4:
            # Average across channels for visualization
            viz = feature_map[0].mean(dim=0).cpu().numpy()
        elif len(feature_map.shape) == 3:
            viz = feature_map[0].cpu().numpy()
        else:
            return None

        # Normalize to 0-255 range
        viz = (viz - viz.min()) / (viz.max() - viz.min() + 1e-8)
        viz = (viz * 255).astype(np.uint8)

        # Apply color map for better visualization
        viz = cv2.applyColorMap(viz, cv2.COLORMAP_JET)

        return viz

    def get_class_probabilities(self, detections: List[Dict]) -> Dict[str, float]:
        """
        Get aggregated class probabilities from detections.

        Args:
            detections: List of detection dictionaries

        Returns:
            Dictionary mapping class names to max confidence for that class
        """
        class_probs = {}

        for det in detections:
            class_name = det['class_name']
            confidence = det['confidence']

            if class_name not in class_probs:
                class_probs[class_name] = confidence
            else:
                # Keep highest confidence for this class
                class_probs[class_name] = max(class_probs[class_name], confidence)

        # Sort by confidence and return top 10
        sorted_probs = dict(sorted(class_probs.items(),
                                   key=lambda x: x[1],
                                   reverse=True)[:10])

        return sorted_probs

    def cleanup(self):
        """Remove hooks and cleanup resources."""
        for hook in self.hooks:
            hook.remove()
        self.feature_maps.clear()
