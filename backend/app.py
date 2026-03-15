"""
Smart Traffic AI - Flask Backend
==================================
REST API server for the Smart Traffic Management system.
Provides endpoints for traffic signal status, vehicle counts,
emergency alerts, and accident detection.

Usage:
    python backend/app.py [--port 5000] [--debug]
    
    Then open http://localhost:5000 for the dashboard.
"""

import os
import sys
import time
import json
import random
import threading
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from traffic_logic.signal_controller import SignalController


# === Flask App Setup ===
app = Flask(__name__, static_folder=str(PROJECT_ROOT / "dashboard"))
CORS(app)

# === Global State ===
signal_controller = SignalController()
simulation_state = {
    "running": True,
    "frame_count": 0,
    "last_update": time.time(),
    "vehicle_counts": {"north": 0, "south": 0, "east": 0, "west": 0},
    "emergency_detected": False,
    "emergency_lane": None,
    "accident_detected": False,
    "accident_confidence": 0.0,
    "detection_history": [],
}


# === Simulation Engine (Demo Mode) ===
class TrafficSimulator:
    """
    Simulates traffic patterns for demo purposes without a camera feed.
    Generates realistic vehicle counts with random fluctuations.
    """

    def __init__(self):
        self.base_counts = {"north": 8, "south": 6, "east": 10, "west": 4}
        self.emergency_probability = 0.03  # 3% chance per update
        self.accident_probability = 0.01   # 1% chance per update
        self._emergency_timer = 0
        self._accident_timer = 0

    def generate_counts(self) -> dict:
        """Generate simulated vehicle counts with realistic variation."""
        counts = {}
        for lane, base in self.base_counts.items():
            # Add random variation (-3 to +5)
            variation = random.randint(-3, 5)
            counts[lane] = max(0, base + variation)

        # Simulate rush hour patterns
        hour = datetime.now().hour
        if 8 <= hour <= 10 or 17 <= hour <= 19:
            # Rush hour: increase all counts
            counts = {k: int(v * 1.5) for k, v in counts.items()}

        return counts

    def check_emergency(self) -> dict:
        """Simulate emergency vehicle detection."""
        if self._emergency_timer > 0:
            self._emergency_timer -= 1
            lane = simulation_state.get("emergency_lane", "north")
            return {
                "emergency_detected": True,
                "emergency_vehicles": [
                    {
                        "bbox": [100, 100, 300, 250],
                        "center": (200, 175),
                        "vehicle_class": "car",
                        "emergency_confidence": 0.95,
                    }
                ],
                "emergency_count": 1,
                "emergency_lane": lane,
            }

        if random.random() < self.emergency_probability:
            self._emergency_timer = random.randint(5, 15)  # 5-15 update cycles
            lane = random.choice(["north", "south", "east", "west"])
            simulation_state["emergency_lane"] = lane
            return {
                "emergency_detected": True,
                "emergency_vehicles": [
                    {
                        "bbox": [100, 100, 300, 250],
                        "center": (200, 175),
                        "vehicle_class": "car",
                        "emergency_confidence": 0.92,
                    }
                ],
                "emergency_count": 1,
                "emergency_lane": lane,
            }

        return {"emergency_detected": False, "emergency_vehicles": [], "emergency_count": 0}

    def check_accident(self) -> dict:
        """Simulate accident detection."""
        if self._accident_timer > 0:
            self._accident_timer -= 1
            return {
                "accident_detected": True,
                "accident_duration": (20 - self._accident_timer) * 2,
                "avg_confidence": 0.88,
            }

        if random.random() < self.accident_probability:
            self._accident_timer = random.randint(10, 20)
            return {
                "accident_detected": True,
                "accident_duration": 0,
                "avg_confidence": 0.85,
            }

        return {"accident_detected": False, "accident_duration": 0, "avg_confidence": 0.0}


simulator = TrafficSimulator()


def simulation_loop():
    """Background thread running the traffic simulation."""
    global simulation_state

    while simulation_state["running"]:
        try:
            # Generate data
            counts = simulator.generate_counts()
            emergency = simulator.check_emergency()
            accident = simulator.check_accident()

            # Update signal controller
            signal_controller.update(counts, emergency, accident)

            # Update shared state
            simulation_state.update({
                "frame_count": simulation_state["frame_count"] + 1,
                "last_update": time.time(),
                "vehicle_counts": counts,
                "emergency_detected": emergency["emergency_detected"],
                "emergency_lane": emergency.get("emergency_lane"),
                "accident_detected": accident["accident_detected"],
                "accident_confidence": accident.get("avg_confidence", 0.0),
            })

            # Record history (keep last 50 snapshots)
            snapshot = {
                "timestamp": time.time(),
                "counts": counts.copy(),
                "signals": signal_controller.get_signal_states(),
                "mode": signal_controller.mode.value,
            }
            simulation_state["detection_history"].append(snapshot)
            if len(simulation_state["detection_history"]) > 50:
                simulation_state["detection_history"] = simulation_state["detection_history"][-50:]

            time.sleep(2)  # Update every 2 seconds

        except Exception as e:
            print(f"Simulation error: {e}")
            time.sleep(5)


# === API Routes ===

@app.route("/")
def serve_dashboard():
    """Serve the dashboard HTML."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    """Serve static dashboard files."""
    return send_from_directory(app.static_folder, filename)


@app.route("/api/status")
def get_status():
    """Get current traffic signal states and system mode."""
    status = signal_controller.get_full_status()
    status["uptime"] = time.time() - simulation_state.get("start_time", time.time())
    return jsonify(status)


@app.route("/api/vehicle-counts")
def get_vehicle_counts():
    """Get current vehicle counts per lane."""
    return jsonify({
        "counts": simulation_state["vehicle_counts"],
        "total": sum(simulation_state["vehicle_counts"].values()),
        "timestamp": simulation_state["last_update"],
    })


@app.route("/api/emergency")
def get_emergency():
    """Get emergency vehicle detection status."""
    return jsonify({
        "emergency_detected": simulation_state["emergency_detected"],
        "emergency_lane": simulation_state["emergency_lane"],
        "mode": signal_controller.mode.value,
        "timestamp": simulation_state["last_update"],
    })


@app.route("/api/accident")
def get_accident():
    """Get accident detection status."""
    return jsonify({
        "accident_detected": simulation_state["accident_detected"],
        "accident_confidence": simulation_state["accident_confidence"],
        "mode": signal_controller.mode.value,
        "timestamp": simulation_state["last_update"],
    })


@app.route("/api/history")
def get_history():
    """Get signal change history."""
    limit = request.args.get("limit", 20, type=int)
    return jsonify({
        "history": signal_controller.get_history(limit),
        "detection_history": simulation_state["detection_history"][-limit:],
    })


@app.route("/api/simulate", methods=["POST"])
def simulate_detection():
    """
    Simulate detection on uploaded data.
    Accepts JSON with manual overrides for testing.
    """
    data = request.get_json() or {}

    if "vehicle_counts" in data:
        counts = data["vehicle_counts"]
    else:
        counts = simulator.generate_counts()

    emergency = {
        "emergency_detected": data.get("emergency", False),
        "emergency_vehicles": [],
        "emergency_count": 1 if data.get("emergency") else 0,
        "emergency_lane": data.get("emergency_lane", "north"),
    }

    accident = {
        "accident_detected": data.get("accident", False),
        "accident_duration": 0,
        "avg_confidence": 0.9 if data.get("accident") else 0.0,
    }

    # Update controller
    signal_controller.update(counts, emergency, accident)

    # Update shared state so dashboard API endpoints reflect the live data
    simulation_state.update({
        "frame_count": simulation_state["frame_count"] + 1,
        "last_update": time.time(),
        "vehicle_counts": counts,
        "emergency_detected": emergency["emergency_detected"],
        "emergency_lane": emergency.get("emergency_lane"),
        "accident_detected": accident["accident_detected"],
        "accident_confidence": accident.get("avg_confidence", 0.0),
    })

    # Record history (keep last 50 snapshots)
    snapshot = {
        "timestamp": time.time(),
        "counts": counts.copy(),
        "signals": signal_controller.get_signal_states(),
        "mode": signal_controller.mode.value,
    }
    simulation_state["detection_history"].append(snapshot)
    if len(simulation_state["detection_history"]) > 50:
        simulation_state["detection_history"] = simulation_state["detection_history"][-50:]

    # Store frame if available
    if "frame_base64" in data:
        simulation_state["latest_frame"] = data["frame_base64"]

    return jsonify({
        "signals": signal_controller.get_signal_states(),
        "mode": signal_controller.mode.value,
        "vehicle_counts": counts,
        "total_vehicles": sum(counts.values()),
    })


@app.route("/api/video-feed")
def get_video_feed():
    """Get the latest annotated video frame from the AI."""
    frame = simulation_state.get("latest_frame")
    if frame:
        return jsonify({"frame": frame, "timestamp": time.time()})
    return jsonify({"error": "No frame available"}), 404


@app.route("/api/control/force-red", methods=["POST"])
def force_all_red():
    """Emergency: force all signals to red."""
    signal_controller.force_all_red("Manual override via API")
    return jsonify({"status": "ok", "signals": signal_controller.get_signal_states()})


@app.route("/api/control/clear-accident", methods=["POST"])
def clear_accident():
    """Clear accident detection state."""
    signal_controller.clear_accident()
    simulator._accident_timer = 0
    simulation_state["accident_detected"] = False
    return jsonify({"status": "ok", "mode": signal_controller.mode.value})


# === Main ===
def main():
    parser = argparse.ArgumentParser(description="Smart Traffic AI Backend")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--no-sim", action="store_true", help="Disable simulation")
    args = parser.parse_args()

    simulation_state["start_time"] = time.time()

    if not args.no_sim:
        print("🚦 Starting traffic simulation engine...")
        sim_thread = threading.Thread(target=simulation_loop, daemon=True)
        sim_thread.start()

    print(f"\n{'='*60}")
    print(f"🚦 Smart Traffic AI Backend")
    print(f"{'='*60}")
    print(f"   Dashboard: http://localhost:{args.port}")
    print(f"   API Base:  http://localhost:{args.port}/api")
    print(f"   Mode:      {'Simulation' if not args.no_sim else 'API Only'}")
    print(f"{'='*60}\n")

    app.run(host="0.0.0.0", port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
