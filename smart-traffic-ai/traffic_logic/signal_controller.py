"""
Signal Controller Module
=========================
The brain of the Smart Traffic AI system.
Controls traffic signals for a 4-way intersection based on:
  1. 🚨 Accident detection (highest priority - all red + alert)
  2. 🚑 Emergency vehicle detection (second priority - instant green)
  3. 🚗 Vehicle density (normal mode - green for busiest lane)

Usage:
    from traffic_logic.signal_controller import SignalController
    
    controller = SignalController()
    controller.update(lane_counts, emergency_info, accident_info)
    states = controller.get_signal_states()
"""

import time
from enum import Enum
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field


class SignalState(Enum):
    """Traffic signal states."""
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"


class SystemMode(Enum):
    """System operating modes."""
    NORMAL = "normal"               # Density-based signal control
    EMERGENCY = "emergency"         # Emergency vehicle priority
    ACCIDENT = "accident"           # All-red, accident alert
    INITIALIZING = "initializing"   # System starting up


@dataclass
class SignalChange:
    """Record of a signal change event."""
    timestamp: float
    lane: str
    old_state: str
    new_state: str
    reason: str
    mode: str


@dataclass
class LaneSignal:
    """State for a single lane's signal."""
    state: SignalState = SignalState.RED
    last_change_time: float = 0.0
    green_duration: float = 0.0
    vehicle_count: int = 0


class SignalController:
    """
    Intelligent traffic signal controller for a 4-way intersection.
    
    Priority Logic:
    ┌─────────────────────────────────────────────────────┐
    │  Priority 1: ACCIDENT DETECTED                      │
    │  → All signals RED                                  │
    │  → Alert emergency services                         │
    │  → Remain until manually cleared                    │
    ├─────────────────────────────────────────────────────┤
    │  Priority 2: EMERGENCY VEHICLE DETECTED             │
    │  → Green for emergency vehicle's lane               │
    │  → All other lanes RED                              │
    │  → Override normal cycling                          │
    ├─────────────────────────────────────────────────────┤
    │  Priority 3: NORMAL OPERATION                       │
    │  → Green for lane with most vehicles                │
    │  → Cycle based on density ratios                    │
    │  → Minimum green time enforced                      │
    └─────────────────────────────────────────────────────┘
    """

    LANES = ["north", "south", "east", "west"]

    def __init__(
        self,
        min_green_time: float = 10.0,
        max_green_time: float = 60.0,
        yellow_time: float = 3.0,
        all_red_time: float = 2.0,
        base_green_time: float = 15.0,
    ):
        """
        Initialize the signal controller.
        
        Args:
            min_green_time: Minimum green light duration (seconds).
            max_green_time: Maximum green light duration (seconds).
            yellow_time: Yellow light duration (seconds).
            all_red_time: All-red clearance time between phase changes (seconds).
            base_green_time: Base green time before density adjustments (seconds).
        """
        self.min_green_time = min_green_time
        self.max_green_time = max_green_time
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time
        self.base_green_time = base_green_time

        # Signal states
        self.signals: Dict[str, LaneSignal] = {
            lane: LaneSignal(state=SignalState.RED, last_change_time=time.time())
            for lane in self.LANES
        }

        # System state
        self.mode = SystemMode.INITIALIZING
        self.current_green_lane: Optional[str] = None
        self.emergency_lane: Optional[str] = None
        self.accident_detected: bool = False
        self.accident_location: Optional[str] = None

        # History
        self.signal_history: List[SignalChange] = []
        self._max_history = 100

        # Timing
        self._last_phase_change = time.time()
        self._phase_start_time = time.time()
        self._in_yellow_phase = False
        self._in_all_red_phase = False
        self._pending_green_lane: Optional[str] = None

        # Initialize with north green
        self._set_lane_green("north", "System initialization")

    def update(
        self,
        lane_counts: Dict[str, int],
        emergency_info: Optional[Dict] = None,
        accident_info: Optional[Dict] = None,
    ) -> Dict[str, str]:
        """
        Update traffic signals based on current conditions.
        
        This is the main method - call it each frame/cycle.
        
        Args:
            lane_counts: Vehicle counts per lane {'north': 5, 'south': 3, ...}
            emergency_info: Emergency detection result dict with:
                           - emergency_detected: bool
                           - emergency_vehicles: list of detections (with 'center')
            accident_info: Accident detection result dict with:
                          - accident_detected: bool
                          - accident_duration: float (seconds)
                          
        Returns:
            Current signal states: {'north': 'green', 'south': 'red', ...}
        """
        now = time.time()

        # Update vehicle counts
        for lane in self.LANES:
            self.signals[lane].vehicle_count = lane_counts.get(lane, 0)

        # Priority 1: Check for accidents
        if accident_info and accident_info.get("accident_detected", False):
            self._handle_accident(accident_info)
            return self.get_signal_states()

        # Clear accident state if no longer detected
        if self.accident_detected and (not accident_info or not accident_info.get("accident_detected")):
            self._clear_accident()

        # Priority 2: Check for emergency vehicles
        if emergency_info and emergency_info.get("emergency_detected", False):
            self._handle_emergency(emergency_info, lane_counts)
            return self.get_signal_states()

        # Clear emergency state if no longer detected
        if self.mode == SystemMode.EMERGENCY and (
            not emergency_info or not emergency_info.get("emergency_detected")
        ):
            self._clear_emergency()

        # Priority 3: Normal density-based operation
        self._handle_normal(lane_counts, now)

        return self.get_signal_states()

    def _handle_accident(self, accident_info: Dict):
        """Handle accident detection - all signals red."""
        if not self.accident_detected:
            self.accident_detected = True
            self.mode = SystemMode.ACCIDENT

            # Set all signals to red
            for lane in self.LANES:
                if self.signals[lane].state != SignalState.RED:
                    self._record_change(lane, self.signals[lane].state, SignalState.RED, "Accident detected")
                    self.signals[lane].state = SignalState.RED
                    self.signals[lane].last_change_time = time.time()

            self.current_green_lane = None
            self.accident_location = accident_info.get("location", "unknown")

    def _clear_accident(self):
        """Clear accident state and resume normal operation."""
        self.accident_detected = False
        self.accident_location = None
        self.mode = SystemMode.NORMAL
        self._record_change("all", SignalState.RED, SignalState.RED, "Accident cleared")

    def _handle_emergency(self, emergency_info: Dict, lane_counts: Dict[str, int]):
        """Handle emergency vehicle - give immediate priority to its lane."""
        emergency_vehicles = emergency_info.get("emergency_vehicles", [])

        if not emergency_vehicles:
            return

        # Find the lane of the first emergency vehicle
        from traffic_logic.lane_detection import LaneDetector
        lane_detector = LaneDetector()

        emergency_lane = None
        for ev in emergency_vehicles:
            center = ev.get("center")
            if center:
                lane = lane_detector.get_lane(center)
                if lane:
                    emergency_lane = lane
                    break

        # If we can't determine the lane, give green to the busiest lane
        if not emergency_lane:
            emergency_lane = max(lane_counts, key=lane_counts.get) if lane_counts else "north"

        # Only change if not already green for this lane
        if self.current_green_lane != emergency_lane or self.mode != SystemMode.EMERGENCY:
            self.mode = SystemMode.EMERGENCY
            self.emergency_lane = emergency_lane
            self._set_lane_green(emergency_lane, f"Emergency vehicle in {emergency_lane} lane")

    def _clear_emergency(self):
        """Clear emergency state and resume normal operation."""
        self.mode = SystemMode.NORMAL
        self.emergency_lane = None

    def _handle_normal(self, lane_counts: Dict[str, int], now: float):
        """Normal density-based signal control."""
        self.mode = SystemMode.NORMAL

        # Handle ongoing yellow phase
        if self._in_yellow_phase:
            elapsed = now - self._phase_start_time
            if elapsed >= self.yellow_time:
                self._in_yellow_phase = False
                self._in_all_red_phase = True
                self._phase_start_time = now

                # Transition yellow → red
                if self.current_green_lane:
                    self.signals[self.current_green_lane].state = SignalState.RED
                    self._record_change(
                        self.current_green_lane, SignalState.YELLOW, SignalState.RED,
                        "Yellow phase complete"
                    )
            return

        # Handle all-red clearance phase
        if self._in_all_red_phase:
            elapsed = now - self._phase_start_time
            if elapsed >= self.all_red_time:
                self._in_all_red_phase = False
                # Now set the pending lane to green
                if self._pending_green_lane:
                    self._set_lane_green(
                        self._pending_green_lane,
                        f"Highest density ({lane_counts.get(self._pending_green_lane, 0)} vehicles)"
                    )
                    self._pending_green_lane = None
            return

        # Check if current green phase should end
        if self.current_green_lane:
            green_elapsed = now - self.signals[self.current_green_lane].last_change_time

            # Calculate dynamic green time based on density
            green_time = self._calculate_green_time(lane_counts, self.current_green_lane)

            if green_elapsed >= green_time:
                # Find next lane (busiest lane that isn't current)
                next_lane = self._get_next_green_lane(lane_counts)

                if next_lane and next_lane != self.current_green_lane:
                    # Start yellow phase
                    self._start_yellow_phase(next_lane)
                elif green_elapsed >= self.max_green_time:
                    # Force change even if same lane is busiest (cycle fairness)
                    candidates = [l for l in self.LANES if l != self.current_green_lane]
                    if candidates:
                        # Pick the busiest among remaining
                        next_lane = max(candidates, key=lambda l: lane_counts.get(l, 0))
                        self._start_yellow_phase(next_lane)

    def _calculate_green_time(self, lane_counts: Dict[str, int], lane: str) -> float:
        """
        Calculate dynamic green time based on vehicle density.
        
        More vehicles = longer green time (up to max).
        """
        total = sum(lane_counts.values())
        if total == 0:
            return self.base_green_time

        lane_count = lane_counts.get(lane, 0)
        density_ratio = lane_count / total

        # Scale: base_time * (1 + density_ratio)
        green_time = self.base_green_time * (1 + density_ratio)
        return max(self.min_green_time, min(self.max_green_time, green_time))

    def _get_next_green_lane(self, lane_counts: Dict[str, int]) -> Optional[str]:
        """Get the lane that should be green next based on vehicle counts."""
        if not lane_counts or all(c == 0 for c in lane_counts.values()):
            # Cycle through lanes in order if no vehicles
            current_idx = self.LANES.index(self.current_green_lane) if self.current_green_lane else -1
            return self.LANES[(current_idx + 1) % len(self.LANES)]

        # Find busiest lane
        return max(lane_counts, key=lane_counts.get)

    def _start_yellow_phase(self, next_lane: str):
        """Start the yellow phase before switching to next lane."""
        if self.current_green_lane:
            self.signals[self.current_green_lane].state = SignalState.YELLOW
            self._record_change(
                self.current_green_lane, SignalState.GREEN, SignalState.YELLOW,
                f"Switching to {next_lane} lane"
            )

        self._in_yellow_phase = True
        self._phase_start_time = time.time()
        self._pending_green_lane = next_lane

    def _set_lane_green(self, lane: str, reason: str):
        """Set a specific lane to green and all others to red."""
        now = time.time()

        # Set all to red first
        for l in self.LANES:
            if l != lane and self.signals[l].state != SignalState.RED:
                self._record_change(l, self.signals[l].state, SignalState.RED, reason)
                self.signals[l].state = SignalState.RED
                self.signals[l].last_change_time = now

        # Set target lane to green
        old_state = self.signals[lane].state
        if old_state != SignalState.GREEN:
            self._record_change(lane, old_state, SignalState.GREEN, reason)

        self.signals[lane].state = SignalState.GREEN
        self.signals[lane].last_change_time = now
        self.current_green_lane = lane

    def _record_change(self, lane: str, old_state, new_state, reason: str):
        """Record a signal change in history."""
        change = SignalChange(
            timestamp=time.time(),
            lane=lane,
            old_state=old_state.value if isinstance(old_state, SignalState) else str(old_state),
            new_state=new_state.value if isinstance(new_state, SignalState) else str(new_state),
            reason=reason,
            mode=self.mode.value,
        )
        self.signal_history.append(change)

        # Trim history
        if len(self.signal_history) > self._max_history:
            self.signal_history = self.signal_history[-self._max_history:]

    # === Public API ===

    def get_signal_states(self) -> Dict[str, str]:
        """
        Get current signal states for all lanes.
        
        Returns:
            {'north': 'green', 'south': 'red', 'east': 'red', 'west': 'red'}
        """
        return {lane: sig.state.value for lane, sig in self.signals.items()}

    def get_full_status(self) -> Dict:
        """Get comprehensive system status."""
        return {
            "mode": self.mode.value,
            "signals": self.get_signal_states(),
            "current_green": self.current_green_lane,
            "vehicle_counts": {
                lane: sig.vehicle_count for lane, sig in self.signals.items()
            },
            "accident_detected": self.accident_detected,
            "accident_location": self.accident_location,
            "emergency_lane": self.emergency_lane,
            "timestamp": time.time(),
        }

    def get_history(self, limit: int = 20) -> List[Dict]:
        """Get recent signal change history."""
        history = self.signal_history[-limit:]
        return [
            {
                "timestamp": h.timestamp,
                "lane": h.lane,
                "old_state": h.old_state,
                "new_state": h.new_state,
                "reason": h.reason,
                "mode": h.mode,
            }
            for h in history
        ]

    def force_all_red(self, reason: str = "Manual override"):
        """Force all signals to red (emergency stop)."""
        for lane in self.LANES:
            if self.signals[lane].state != SignalState.RED:
                self._record_change(lane, self.signals[lane].state, SignalState.RED, reason)
                self.signals[lane].state = SignalState.RED
        self.current_green_lane = None

    def clear_accident(self):
        """Manually clear accident state."""
        self._clear_accident()

    def set_mode(self, mode: str):
        """Manually set operating mode."""
        try:
            self.mode = SystemMode(mode)
        except ValueError:
            raise ValueError(f"Invalid mode: {mode}. Must be one of: {[m.value for m in SystemMode]}")
