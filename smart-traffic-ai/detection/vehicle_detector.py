"""
Vehicle Detector Module
========================
Wraps YOLOv8 for real-time vehicle detection in traffic camera frames.
Detects: car, motorcycle, bus, truck, bicycle.

Usage:
    from detection.vehicle_detector import VehicleDetector
    
    detector = VehicleDetector()
    detections = detector.detect(frame)
    # Returns: [{'bbox': [x1,y1,x2,y2], 'class': 'car', 'confidence': 0.92}, ...]
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Vehicle class IDs in COCO
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    1: "bicycle",
}


class VehicleDetector:
    """
    YOLOv8-based vehicle detector for traffic monitoring.
    
    Attributes:
        model: YOLOv8 model instance
        confidence_threshold: Minimum confidence for detection
        vehicle_class_ids: Set of COCO class IDs for vehicles
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "",
    ):
        """
        Initialize the vehicle detector.
        
        Args:
            model_path: Path to YOLOv8 weights. If None, uses pretrained yolov8n.
            confidence_threshold: Minimum detection confidence (0-1).
            iou_threshold: NMS IoU threshold.
            device: Device to run on ('', 'cpu', 'cuda', '0').
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.vehicle_class_ids = set(VEHICLE_CLASSES.keys())

        # Load model
        self._load_model(model_path)

    def _load_model(self, model_path: Optional[str]):
        """Load the YOLOv8 model."""
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")

        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            # Use default pretrained model
            default_path = PROJECT_ROOT / "models" / "vehicle_detection" / "vehicle_yolov8n.pt"
            if default_path.exists():
                self.model = YOLO(str(default_path))
            else:
                # Download pretrained yolov8n
                self.model = YOLO("yolov8n.pt")

    def detect(self, frame: np.ndarray, draw: bool = False) -> List[Dict]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: BGR image (numpy array from OpenCV).
            draw: If True, draw bounding boxes on frame (modifies in place).
            
        Returns:
            List of detections, each containing:
                - bbox: [x1, y1, x2, y2] bounding box coordinates
                - class: Vehicle class name (car, truck, bus, motorcycle, bicycle)
                - class_id: COCO class ID
                - confidence: Detection confidence (0-1)
                - center: (cx, cy) center point of bounding box
        """
        # Run YOLOv8 inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device if self.device else None,
            verbose=False,
        )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0])

                # Filter to vehicle classes only
                if cls_id not in self.vehicle_class_ids:
                    continue

                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                detection = {
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "class": VEHICLE_CLASSES.get(cls_id, "unknown"),
                    "class_id": cls_id,
                    "confidence": confidence,
                    "center": (float((x1 + x2) / 2), float((y1 + y2) / 2)),
                }
                detections.append(detection)

        # Optionally draw on frame
        if draw and detections:
            self._draw_detections(frame, detections)

        return detections

    def _draw_detections(self, frame: np.ndarray, detections: List[Dict]):
        """Draw bounding boxes and labels on the frame."""
        import cv2

        colors = {
            "car": (0, 255, 0),       # Green
            "truck": (255, 165, 0),    # Orange
            "bus": (0, 0, 255),        # Red
            "motorcycle": (255, 255, 0),  # Cyan
            "bicycle": (255, 0, 255),  # Magenta
        }

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            cls = det["class"]
            conf = det["confidence"]
            color = colors.get(cls, (0, 255, 0))

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{cls} {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1
            )
            cv2.putText(
                frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )

    def count_by_class(self, frame: np.ndarray) -> Dict[str, int]:
        """
        Count vehicles by class in a frame.
        
        Returns:
            Dictionary mapping class names to counts.
            Example: {'car': 5, 'truck': 2, 'bus': 1}
        """
        detections = self.detect(frame)
        counts = {}
        for det in detections:
            cls = det["class"]
            counts[cls] = counts.get(cls, 0) + 1
        return counts

    def get_vehicle_crops(self, frame: np.ndarray) -> List[Tuple[np.ndarray, Dict]]:
        """
        Get cropped images of each detected vehicle.
        
        Returns:
            List of (crop_image, detection_dict) tuples.
            Useful for passing crops to the emergency vehicle classifier.
        """
        detections = self.detect(frame)
        crops = []

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            # Ensure bounds are within frame
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2].copy()
                crops.append((crop, det))

        return crops
