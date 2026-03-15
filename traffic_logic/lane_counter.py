"""
Lane Counter Module
====================
Combines vehicle detection with lane assignment to count
vehicles per lane at a 4-way intersection.

Usage:
    from traffic_logic.lane_counter import LaneCounter
    
    counter = LaneCounter()
    counts = counter.count_vehicles(frame)
    # Returns: {'north': 5, 'south': 3, 'east': 8, 'west': 2}
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import deque

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection.vehicle_detector import VehicleDetector
from traffic_logic.lane_detection import LaneDetector


class LaneCounter:
    """
    Counts vehicles in each lane of a 4-way intersection.
    
    Combines:
    - VehicleDetector: Detects vehicles in frame
    - LaneDetector: Assigns each vehicle to a lane
    
    Also tracks historical counts for trend analysis.
    """

    def __init__(
        self,
        vehicle_detector: Optional[VehicleDetector] = None,
        lane_detector: Optional[LaneDetector] = None,
        frame_width: int = 1920,
        frame_height: int = 1080,
        history_size: int = 30,
    ):
        """
        Initialize the lane counter.
        
        Args:
            vehicle_detector: Pre-configured VehicleDetector instance.
            lane_detector: Pre-configured LaneDetector instance.
            frame_width: Frame width (used if creating default LaneDetector).
            frame_height: Frame height (used if creating default LaneDetector).
            history_size: Number of historical counts to keep.
        """
        self.vehicle_detector = vehicle_detector or VehicleDetector()
        self.lane_detector = lane_detector or LaneDetector(frame_width, frame_height)
        self.history_size = history_size

        # Historical data
        self._count_history: Dict[str, deque] = {
            lane: deque(maxlen=history_size)
            for lane in LaneDetector.LANES
        }
        self._timestamp_history = deque(maxlen=history_size)

        # Current state
        self._current_counts: Dict[str, int] = {lane: 0 for lane in LaneDetector.LANES}
        self._current_detections: List[Dict] = []
        self._last_update_time: float = 0

    def count_vehicles(self, frame: np.ndarray) -> Dict[str, int]:
        """
        Count vehicles in each lane from a camera frame.
        
        Args:
            frame: BGR image (numpy array) from traffic camera.
            
        Returns:
            Dictionary mapping lane names to vehicle counts.
            Example: {'north': 5, 'south': 3, 'east': 8, 'west': 2}
        """
        # Detect vehicles
        detections = self.vehicle_detector.detect(frame)
        self._current_detections = detections

        # Assign to lanes
        counts = {lane: 0 for lane in LaneDetector.LANES}

        for det in detections:
            center = det["center"]
            lane = self.lane_detector.get_lane(center)
            if lane:
                counts[lane] += 1

        # Update state
        self._current_counts = counts
        self._last_update_time = time.time()

        # Record history
        for lane in LaneDetector.LANES:
            self._count_history[lane].append(counts[lane])
        self._timestamp_history.append(self._last_update_time)

        return counts

    def get_current_counts(self) -> Dict[str, int]:
        """Get the most recent vehicle counts per lane."""
        return self._current_counts.copy()

    def get_busiest_lane(self) -> Tuple[str, int]:
        """
        Get the lane with the most vehicles.
        
        Returns:
            Tuple of (lane_name, count).
        """
        if not self._current_counts:
            return ("north", 0)
        busiest = max(self._current_counts, key=self._current_counts.get)
        return busiest, self._current_counts[busiest]

    def get_lane_ranking(self) -> List[Tuple[str, int]]:
        """
        Get lanes ranked by vehicle count (descending).
        
        Returns:
            List of (lane_name, count) tuples sorted by count.
        """
        return sorted(
            self._current_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

    def get_average_counts(self, window: int = 10) -> Dict[str, float]:
        """
        Get average vehicle counts over the last N frames.
        
        Args:
            window: Number of recent frames to average over.
            
        Returns:
            Dictionary mapping lane names to average counts.
        """
        averages = {}
        for lane in LaneDetector.LANES:
            history = list(self._count_history[lane])
            recent = history[-window:] if len(history) >= window else history
            averages[lane] = sum(recent) / len(recent) if recent else 0.0
        return averages

    def get_total_vehicles(self) -> int:
        """Get total vehicles across all lanes."""
        return sum(self._current_counts.values())

    def get_density_ratios(self) -> Dict[str, float]:
        """
        Get the vehicle density ratio for each lane.
        
        Returns:
            Dictionary mapping lane names to density ratios (0.0 - 1.0).
            The busiest lane has ratio 1.0, others are proportional.
        """
        total = self.get_total_vehicles()
        if total == 0:
            return {lane: 0.0 for lane in LaneDetector.LANES}

        max_count = max(self._current_counts.values())
        if max_count == 0:
            return {lane: 0.0 for lane in LaneDetector.LANES}

        return {
            lane: count / max_count
            for lane, count in self._current_counts.items()
        }

    def get_detailed_info(self) -> Dict:
        """
        Get detailed information about current lane counts and detections.
        
        Returns:
            Comprehensive dictionary with counts, rankings, detections, etc.
        """
        return {
            "counts": self._current_counts.copy(),
            "total_vehicles": self.get_total_vehicles(),
            "busiest_lane": self.get_busiest_lane(),
            "ranking": self.get_lane_ranking(),
            "density_ratios": self.get_density_ratios(),
            "average_counts": self.get_average_counts(),
            "num_detections": len(self._current_detections),
            "last_update": self._last_update_time,
            "detections_by_class": self._count_by_class(),
        }

    def _count_by_class(self) -> Dict[str, int]:
        """Count detections by vehicle class."""
        counts = {}
        for det in self._current_detections:
            cls = det["class"]
            counts[cls] = counts.get(cls, 0) + 1
        return counts

    def draw_counts(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw lane ROIs and vehicle counts on the frame.
        
        Args:
            frame: BGR image (numpy array).
            
        Returns:
            Annotated frame.
        """
        import cv2

        # Draw lane ROIs
        frame = self.lane_detector.draw_rois(frame, alpha=0.2)

        # Draw vehicle detections
        self.vehicle_detector.detect(frame, draw=True)

        # Draw count overlay
        y_offset = 30
        for lane, count in self.get_lane_ranking():
            text = f"{lane.upper()}: {count} vehicles"
            cv2.putText(
                frame, text, (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            y_offset += 35

        # Total
        total = self.get_total_vehicles()
        cv2.putText(
            frame, f"TOTAL: {total} vehicles", (10, y_offset + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2
        )

        return frame
