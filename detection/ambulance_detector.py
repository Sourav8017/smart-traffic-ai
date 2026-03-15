"""
Ambulance / Emergency Vehicle Detector Module
===============================================
Classifies cropped vehicle images as emergency or non-emergency
using a ResNet18-based CNN model.

Usage:
    from detection.ambulance_detector import AmbulanceDetector
    
    detector = AmbulanceDetector()
    is_emergency, confidence = detector.is_emergency(vehicle_crop)
"""

import os
import sys
import json
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent


class AmbulanceDetector:
    """
    Emergency vehicle classifier using a trained ResNet18 CNN.
    
    Classifies cropped vehicle images as 'emergency' or 'non_emergency'.
    Designed to work with vehicle crops from VehicleDetector.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        confidence_threshold: float = 0.7,
        device: str = "",
    ):
        """
        Initialize the emergency vehicle detector.
        
        Args:
            model_path: Path to trained model weights (.pth).
            config_path: Path to model config.json.
            confidence_threshold: Minimum confidence to classify as emergency.
            device: Device to run on ('', 'cpu', 'cuda').
        """
        self.confidence_threshold = confidence_threshold
        self.device = self._get_device(device)
        self.classes = ["emergency", "non_emergency"]
        self.input_size = 224
        self.normalize_mean = [0.485, 0.456, 0.406]
        self.normalize_std = [0.229, 0.224, 0.225]

        # Load config if available
        self._load_config(config_path)

        # Load model
        self.model = self._load_model(model_path)

        # Create transform pipeline
        self.transform = self._create_transform()

    def _get_device(self, device_str: str):
        """Get the computation device."""
        import torch
        if device_str:
            return torch.device(device_str)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_config(self, config_path: Optional[str]):
        """Load model configuration."""
        if config_path and os.path.exists(config_path):
            cfg_file = config_path
        else:
            cfg_file = PROJECT_ROOT / "models" / "emergency_detection" / "config.json"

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

    def _load_model(self, model_path: Optional[str]):
        """Load the trained ResNet18 model."""
        import torch
        import torch.nn as nn
        from torchvision import models

        # Build model architecture (must match training script)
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

        # Load weights if available
        if model_path is None:
            model_path = PROJECT_ROOT / "models" / "emergency_detection" / "emergency_classifier.pth"

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            print(f"✅ Emergency model loaded from: {model_path}")
        else:
            print(f"⚠️  No trained model found at: {model_path}")
            print(f"   Run training first: python training/train_emergency_model.py")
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

    def is_emergency(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Classify a vehicle image as emergency or non-emergency.
        
        Args:
            image: BGR image (numpy array) of a cropped vehicle.
            
        Returns:
            Tuple of (is_emergency: bool, confidence: float)
        """
        import torch
        import cv2

        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Preprocess
        input_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(1)

        predicted_class = self.classes[predicted.item()]
        conf = confidence.item()

        is_emerg = (predicted_class == "emergency" and conf >= self.confidence_threshold)

        return is_emerg, conf

    def classify_batch(self, images: List[np.ndarray]) -> List[Tuple[bool, float]]:
        """
        Classify a batch of vehicle images.
        
        Args:
            images: List of BGR images (numpy arrays).
            
        Returns:
            List of (is_emergency, confidence) tuples.
        """
        import torch
        import cv2

        if not images:
            return []

        # Preprocess batch
        tensors = []
        for img in images:
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            tensors.append(self.transform(img_rgb))

        batch = torch.stack(tensors).to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(batch)
            probabilities = torch.softmax(outputs, dim=1)

        results = []
        for i in range(len(images)):
            conf, pred = probabilities[i].max(0)
            predicted_class = self.classes[pred.item()]
            is_emerg = (predicted_class == "emergency" and conf.item() >= self.confidence_threshold)
            results.append((is_emerg, conf.item()))

        return results

    def scan_frame_for_emergency(
        self,
        frame: np.ndarray,
        vehicle_crops: List[Tuple[np.ndarray, Dict]]
    ) -> Dict:
        """
        Scan all detected vehicles in a frame for emergency vehicles.
        
        Args:
            frame: Full frame image.
            vehicle_crops: List of (crop_image, detection_dict) from VehicleDetector.
            
        Returns:
            Dictionary with:
                - emergency_detected: bool
                - emergency_vehicles: list of emergency vehicle detections
                - emergency_count: int
        """
        emergency_vehicles = []

        if not vehicle_crops:
            return {
                "emergency_detected": False,
                "emergency_vehicles": [],
                "emergency_count": 0,
            }

        # Classify all crops
        crops = [crop for crop, _ in vehicle_crops]
        results = self.classify_batch(crops)

        for (crop, det), (is_emerg, conf) in zip(vehicle_crops, results):
            if is_emerg:
                emergency_vehicles.append({
                    "bbox": det["bbox"],
                    "center": det["center"],
                    "vehicle_class": det["class"],
                    "emergency_confidence": conf,
                })

        return {
            "emergency_detected": len(emergency_vehicles) > 0,
            "emergency_vehicles": emergency_vehicles,
            "emergency_count": len(emergency_vehicles),
        }
