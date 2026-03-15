"""
Accident Detector Module
=========================
Detects traffic accidents in camera frames using a ResNet18-based CNN.
Includes temporal smoothing to reduce false positives.

Usage:
    from detection.accident_detector import AccidentDetector
    
    detector = AccidentDetector()
    is_accident, confidence = detector.detect_accident(frame)
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from collections import deque

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent


class AccidentDetector:
    """
    Accident detection using a trained ResNet18 CNN with temporal smoothing.
    
    Uses a sliding window of N frames to reduce false positives.
    An accident is confirmed only if M out of N consecutive frames
    are classified as accident.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        confidence_threshold: float = 0.75,
        temporal_window: int = 5,
        temporal_min_positive: int = 3,
        device: str = "",
    ):
        """
        Initialize the accident detector.
        
        Args:
            model_path: Path to trained model weights (.pth).
            config_path: Path to model config.json.
            confidence_threshold: Minimum confidence for accident classification.
            temporal_window: Number of recent frames to consider (N).
            temporal_min_positive: Minimum positive frames to confirm accident (M).
            device: Device to run on ('', 'cpu', 'cuda').
        """
        self.confidence_threshold = confidence_threshold
        self.temporal_window = temporal_window
        self.temporal_min_positive = temporal_min_positive
        self.device = self._get_device(device)
        self.classes = ["accident", "non_accident"]
        self.input_size = 224
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]

        # Temporal smoothing state
        self._prediction_history = deque(maxlen=temporal_window)
        self._confidence_history = deque(maxlen=temporal_window)
        self._accident_active = False
        self._accident_start_time = None

        # Load config and model
        self._load_config(config_path)
        self.model = self._load_model(model_path)
        self.transform = self._create_transform()

    def _get_device(self, device_str: str):
        """Get computation device."""
        import torch
        if device_str:
            return torch.device(device_str)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_config(self, config_path: Optional[str]):
        """Load model configuration."""
        if config_path and os.path.exists(config_path):
            cfg_file = config_path
        else:
            cfg_file = PROJECT_ROOT / "models" / "accident_detection" / "config.json"

        if os.path.exists(cfg_file):
            with open(cfg_file, "r") as f:
                config = json.load(f)
            self.classes = config.get("classes", self.classes)
            self.input_size = config.get("input_size", self.input_size)
            self.normalize_mean = config.get("normalize_mean", self.normalize_mean)
            self.normalize_std = config.get("normalize_std", self.normalize_std)
            self.confidence_threshold = config.get(
                "confidence_threshold", self.confidence_threshold
            )
            self.temporal_window = config.get(
                "temporal_smoothing_frames", self.temporal_window
            )

    def _load_model(self, model_path: Optional[str]):
        """Load the trained ResNet18 model."""
        import torch
        import torch.nn as nn
        from torchvision import models

        model = models.resnet18(weights=None)
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, len(self.classes))
        )

        if model_path is None:
            model_path = PROJECT_ROOT / "models" / "accident_detection" / "accident_classifier.pth"

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            print(f"✅ Accident model loaded from: {model_path}")
        else:
            print(f"⚠️  No trained model found at: {model_path}")
            print(f"   Run training first: python training/train_accident_model.py")
            print(f"   Using untrained model (predictions will be random)")

        model = model.to(self.device)
        model.eval()
        return model

    def _create_transform(self):
        """Create the image preprocessing pipeline."""
        from torchvision import transforms

        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.normalize_mean, std=self.normalize_std),
        ])

    def _classify_frame(self, frame: np.ndarray) -> Tuple[str, float]:
        """
        Classify a single frame (raw prediction without temporal smoothing).
        
        Returns:
            Tuple of (predicted_class, confidence)
        """
        import torch
        import cv2

        # Convert BGR to RGB
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame

        # Preprocess
        input_tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(1)

        return self.classes[predicted.item()], confidence.item()

    def detect_accident(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Detect if an accident is occurring in the frame.
        Uses temporal smoothing for robust detection.
        
        Args:
            frame: BGR image (numpy array) from traffic camera.
            
        Returns:
            Tuple of (is_accident: bool, confidence: float)
                - is_accident: True if accident confirmed after temporal smoothing
                - confidence: Average confidence over positive frames
        """
        # Get raw prediction
        predicted_class, confidence = self._classify_frame(frame)

        # Record prediction
        is_positive = (predicted_class == "accident" and confidence >= self.confidence_threshold)
        self._prediction_history.append(is_positive)
        self._confidence_history.append(confidence if is_positive else 0.0)

        # Apply temporal smoothing
        positive_count = sum(self._prediction_history)
        is_accident = positive_count >= self.temporal_min_positive

        # Track accident state
        if is_accident and not self._accident_active:
            self._accident_active = True
            self._accident_start_time = time.time()
        elif not is_accident and self._accident_active:
            self._accident_active = False
            self._accident_start_time = None

        # Calculate average confidence over positive frames
        positive_confidences = [c for c in self._confidence_history if c > 0]
        avg_confidence = np.mean(positive_confidences) if positive_confidences else 0.0

        return is_accident, float(avg_confidence)

    def detect_accident_single(self, frame: np.ndarray) -> Tuple[bool, float]:
        """
        Single-frame accident detection (no temporal smoothing).
        Useful for image-by-image analysis.
        
        Args:
            frame: BGR image (numpy array).
            
        Returns:
            Tuple of (is_accident: bool, confidence: float)
        """
        predicted_class, confidence = self._classify_frame(frame)
        is_accident = (predicted_class == "accident" and confidence >= self.confidence_threshold)
        return is_accident, confidence

    def get_status(self) -> Dict:
        """
        Get the current accident detection status.
        
        Returns:
            Dictionary with detection state information.
        """
        positive_count = sum(self._prediction_history) if self._prediction_history else 0
        positive_confidences = [c for c in self._confidence_history if c > 0]

        return {
            "accident_detected": self._accident_active,
            "accident_duration": (
                time.time() - self._accident_start_time
                if self._accident_start_time else 0
            ),
            "positive_frames": positive_count,
            "total_frames": len(self._prediction_history),
            "threshold_frames": self.temporal_min_positive,
            "avg_confidence": float(np.mean(positive_confidences)) if positive_confidences else 0.0,
            "confidence_threshold": self.confidence_threshold,
        }

    def reset(self):
        """Reset the temporal smoothing state."""
        self._prediction_history.clear()
        self._confidence_history.clear()
        self._accident_active = False
        self._accident_start_time = None
