"""
Lane Detection Module
======================
Defines Regions of Interest (ROIs) for a 4-way intersection.
Maps vehicle positions to specific lanes (North, South, East, West).

Usage:
    from traffic_logic.lane_detection import LaneDetector
    
    detector = LaneDetector(frame_width=1920, frame_height=1080)
    lane = detector.get_lane((x_center, y_center))
    # Returns: 'north', 'south', 'east', or 'west'
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class LaneDetector:
    """
    Defines and manages lane ROIs for a 4-way intersection.
    
    The intersection is divided into 4 quadrants:
    
        ┌─────────────┬─────────────┐
        │             │             │
        │   NORTH     │   NORTH     │
        │   (incoming)│   (outgoing)│
        │             │             │
        ├─────────────┼─────────────┤
        │             │             │
        │   WEST      │   EAST      │
        │             │             │
        │             │             │
        ├─────────────┼─────────────┤
        │             │             │
        │   SOUTH     │   SOUTH     │
        │   (outgoing)│   (incoming)│
        │             │             │
        └─────────────┴─────────────┘
        
    Each incoming lane has a signal (red/yellow/green).
    We count vehicles waiting in each incoming lane.
    """

    LANES = ["north", "south", "east", "west"]

    def __init__(
        self,
        frame_width: int = 1920,
        frame_height: int = 1080,
        custom_rois: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    ):
        """
        Initialize lane detector.
        
        Args:
            frame_width: Width of the camera frame in pixels.
            frame_height: Height of the camera frame in pixels.
            custom_rois: Optional custom ROI polygons for each lane.
                         Dict mapping lane_name -> list of (x, y) polygon vertices.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height

        if custom_rois:
            self.rois = custom_rois
        else:
            self.rois = self._create_default_rois()

    def _create_default_rois(self) -> Dict[str, List[Tuple[int, int]]]:
        """
        Create default ROI polygons for a 4-way intersection.
        
        Assumes the camera is positioned above the intersection,
        looking straight down, with the intersection centered.
        """
        w = self.frame_width
        h = self.frame_height

        # Center of frame (intersection center)
        cx, cy = w // 2, h // 2

        # Lane widths (as fraction of frame)
        margin_x = int(w * 0.15)  # Horizontal margin
        margin_y = int(h * 0.15)  # Vertical margin

        rois = {
            # North lane: top area, incoming from top
            "north": [
                (cx - margin_x, 0),            # Top-left
                (cx + margin_x, 0),            # Top-right
                (cx + margin_x, cy - margin_y), # Bottom-right
                (cx - margin_x, cy - margin_y), # Bottom-left
            ],
            # South lane: bottom area, incoming from bottom
            "south": [
                (cx - margin_x, cy + margin_y),  # Top-left
                (cx + margin_x, cy + margin_y),  # Top-right
                (cx + margin_x, h),              # Bottom-right
                (cx - margin_x, h),              # Bottom-left
            ],
            # East lane: right area, incoming from right
            "east": [
                (cx + margin_x, cy - margin_y),   # Top-left
                (w, cy - margin_y),               # Top-right
                (w, cy + margin_y),               # Bottom-right
                (cx + margin_x, cy + margin_y),   # Bottom-left
            ],
            # West lane: left area, incoming from left
            "west": [
                (0, cy - margin_y),               # Top-left
                (cx - margin_x, cy - margin_y),   # Top-right
                (cx - margin_x, cy + margin_y),   # Bottom-right
                (0, cy + margin_y),               # Bottom-left
            ],
        }

        return rois

    def get_lane(self, point: Tuple[float, float]) -> Optional[str]:
        """
        Determine which lane a point belongs to.
        
        Args:
            point: (x, y) coordinate (typically center of vehicle bounding box).
            
        Returns:
            Lane name ('north', 'south', 'east', 'west') or None if outside all lanes.
        """
        x, y = point

        for lane_name, polygon in self.rois.items():
            if self._point_in_polygon(x, y, polygon):
                return lane_name

        return None

    def _point_in_polygon(
        self, x: float, y: float, polygon: List[Tuple[int, int]]
    ) -> bool:
        """
        Ray casting algorithm to check if point is inside polygon.
        """
        n = len(polygon)
        inside = False
        j = n - 1

        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i

        return inside

    def get_all_lane_assignments(
        self, vehicle_centers: List[Tuple[float, float]]
    ) -> Dict[str, List[int]]:
        """
        Assign all vehicles to lanes.
        
        Args:
            vehicle_centers: List of (x, y) center points for each vehicle.
            
        Returns:
            Dictionary mapping lane names to lists of vehicle indices.
        """
        assignments = {lane: [] for lane in self.LANES}

        for idx, center in enumerate(vehicle_centers):
            lane = self.get_lane(center)
            if lane:
                assignments[lane].append(idx)

        return assignments

    def draw_rois(self, frame: np.ndarray, alpha: float = 0.3) -> np.ndarray:
        """
        Draw lane ROIs on the frame for visualization.
        
        Args:
            frame: BGR image (numpy array).
            alpha: Transparency of the overlay (0-1).
            
        Returns:
            Frame with overlaid ROIs.
        """
        import cv2

        overlay = frame.copy()

        colors = {
            "north": (0, 0, 255),     # Red
            "south": (0, 255, 0),     # Green
            "east": (255, 0, 0),      # Blue
            "west": (0, 255, 255),    # Yellow
        }

        for lane_name, polygon in self.rois.items():
            pts = np.array(polygon, dtype=np.int32)
            color = colors.get(lane_name, (128, 128, 128))

            # Fill polygon
            cv2.fillPoly(overlay, [pts], color)

            # Draw border
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

            # Label
            centroid_x = int(np.mean([p[0] for p in polygon]))
            centroid_y = int(np.mean([p[1] for p in polygon]))
            cv2.putText(
                frame, lane_name.upper(),
                (centroid_x - 30, centroid_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )

        # Blend
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def set_roi(self, lane_name: str, polygon: List[Tuple[int, int]]):
        """
        Update the ROI for a specific lane.
        
        Args:
            lane_name: Lane to update ('north', 'south', 'east', 'west').
            polygon: List of (x, y) vertices defining the ROI polygon.
        """
        if lane_name not in self.LANES:
            raise ValueError(f"Invalid lane name: {lane_name}. Must be one of {self.LANES}")
        self.rois[lane_name] = polygon

    def get_roi_info(self) -> Dict:
        """Get information about all configured ROIs."""
        info = {}
        for lane_name, polygon in self.rois.items():
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            info[lane_name] = {
                "polygon": polygon,
                "centroid": (int(np.mean(xs)), int(np.mean(ys))),
                "area": self._polygon_area(polygon),
            }
        return info

    def _polygon_area(self, polygon: List[Tuple[int, int]]) -> float:
        """Calculate polygon area using the Shoelace formula."""
        n = len(polygon)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += polygon[i][0] * polygon[j][1]
            area -= polygon[j][0] * polygon[i][1]
        return abs(area) / 2.0
