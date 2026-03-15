"""
Smart Traffic AI - Live Video Inference Pipeline
==================================================
Connects a webcam or YouTube video to the AI detection system
and streams real results to the dashboard.

Usage:
    # Webcam:
    python live_inference.py --source 0

    # YouTube Video:
    python live_inference.py --source "https://www.youtube.com/watch?v=XXXXX"

    # Video file:
    python live_inference.py --source path/to/video.mp4

Make sure the backend is running first:
    python backend/app.py --no-sim
"""

import os
import sys
import time
import argparse
import threading
from pathlib import Path

import cv2
import numpy as np
import requests

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection.vehicle_detector import VehicleDetector
from detection.ambulance_detector import AmbulanceDetector
from detection.accident_detector import AccidentDetector
from traffic_logic.lane_detection import LaneDetector


# ─── YouTube URL Extraction ────────────────────────────────────────────

def get_youtube_stream_url(youtube_url: str) -> str:
    """Extract a direct video stream URL from a YouTube link using yt-dlp."""
    try:
        import yt_dlp
    except ImportError:
        print("❌ yt-dlp is required for YouTube videos.")
        print("   Install it:  pip install yt-dlp")
        sys.exit(1)

    print(f"🔗 Extracting stream URL from: {youtube_url}")

    ydl_opts = {
        "format": "best[height<=720][ext=mp4]/best[height<=720]/best",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        stream_url = info["url"]
        title = info.get("title", "Unknown")
        print(f"   Video: {title}")
        print(f"   Stream URL extracted ✅")
        return stream_url


def is_youtube_url(source: str) -> bool:
    """Check if the source is a YouTube URL."""
    return any(domain in source for domain in [
        "youtube.com", "youtu.be", "youtube-nocookie.com"
    ])


# ─── Live Inference Engine ──────────────────────────────────────────────

class LiveInferenceEngine:
    """
    Runs all 3 AI models on live video frames and sends
    results to the Flask backend dashboard.
    """

    def __init__(self, backend_url: str = "http://localhost:5000", device: str = ""):
        print("\n🚀 Initializing AI Models...")
        print("=" * 50)

        # Load AI models
        self.vehicle_detector = VehicleDetector(device=device)
        print("   ✅ Vehicle Detector (YOLOv8)")

        self.ambulance_detector = AmbulanceDetector(device=device)
        print("   ✅ Emergency Vehicle Classifier (ResNet18)")

        self.accident_detector = AccidentDetector(device=device)
        print("   ✅ Accident Detector (ResNet18)")

        # Lane detection (will be configured when first frame arrives)
        self.lane_detector = None

        self.backend_url = backend_url
        self.frame_count = 0
        self.fps = 0.0

    def _init_lane_detector(self, frame_width: int, frame_height: int):
        """Initialize the lane detector once we know the frame dimensions."""
        self.lane_detector = LaneDetector(frame_width, frame_height)
        print(f"   ✅ Lane Detector ({frame_width}x{frame_height})")

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Run all AI detections on a single frame.

        Returns a results dict with vehicle counts, emergency info,
        and accident info.
        """
        h, w = frame.shape[:2]

        # Lazy init lane detector with actual frame size
        if self.lane_detector is None:
            self._init_lane_detector(w, h)

        # ── Step 1: Detect vehicles ──
        detections = self.vehicle_detector.detect(frame, draw=True)

        # ── Step 2: Assign vehicles to lanes ──
        lane_counts = {"north": 0, "south": 0, "east": 0, "west": 0}
        for det in detections:
            lane = self.lane_detector.get_lane(det["center"])
            if lane:
                lane_counts[lane] += 1

        # ── Step 3: Check for emergency vehicles ──
        vehicle_crops = self.vehicle_detector.get_vehicle_crops(frame)
        emergency_info = self.ambulance_detector.scan_frame_for_emergency(
            frame, vehicle_crops
        )

        # Determine which lane the emergency vehicle is in
        emergency_lane = None
        if emergency_info["emergency_detected"] and emergency_info["emergency_vehicles"]:
            ev = emergency_info["emergency_vehicles"][0]
            emergency_lane = self.lane_detector.get_lane(ev["center"])

        # ── Step 4: Check for accidents ──
        is_accident, accident_conf = self.accident_detector.detect_accident(frame)

        # ── Build results ──
        results = {
            "vehicle_counts": lane_counts,
            "total_vehicles": sum(lane_counts.values()),
            "detections": len(detections),
            "emergency": emergency_info["emergency_detected"],
            "emergency_lane": emergency_lane or "north",
            "emergency_count": emergency_info["emergency_count"],
            "accident": is_accident,
            "accident_confidence": accident_conf,
        }

        return results

    def send_to_backend(self, results: dict, frame_base64: str = None):
        """Send detection results to the Flask backend."""
        try:
            payload = {
                "vehicle_counts": results["vehicle_counts"],
                "emergency": results["emergency"],
                "emergency_lane": results["emergency_lane"],
                "accident": results["accident"],
            }
            if frame_base64:
                payload["frame_base64"] = frame_base64

            requests.post(
                f"{self.backend_url}/api/simulate",
                json=payload,
                timeout=1,
            )
        except requests.exceptions.ConnectionError:
            pass  # Backend not running, that's OK
        except Exception:
            pass

    def draw_overlay(self, frame: np.ndarray, results: dict) -> np.ndarray:
        """Draw status overlay on the video frame."""
        h, w = frame.shape[:2]

        # Draw a semi-transparent info panel at the top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # Title
        cv2.putText(frame, "Smart Traffic AI - LIVE", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 150, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Vehicle counts per lane
        y = 60
        counts = results["vehicle_counts"]
        for lane in ["north", "south", "east", "west"]:
            count = counts.get(lane, 0)
            color = (0, 255, 0) if count < 5 else (0, 255, 255) if count < 10 else (0, 0, 255)
            cv2.putText(frame, f"{lane.upper()}: {count}", (10 + list(counts.keys()).index(lane) * 160, y),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Total
        cv2.putText(frame, f"Total: {results['total_vehicles']} vehicles",
                     (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Emergency alert
        if results["emergency"]:
            cv2.putText(frame, f"🚨 EMERGENCY VEHICLE ({results['emergency_lane'].upper()})",
                         (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # Flashing red border
            if int(time.time() * 3) % 2 == 0:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)

        # Accident alert
        if results["accident"]:
            cv2.putText(frame, f"ACCIDENT DETECTED! ({results['accident_confidence']:.0%})",
                         (w // 2 - 200, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
            # Red border
            cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 6)

        # Draw lane ROIs
        if self.lane_detector:
            frame = self.lane_detector.draw_rois(frame, alpha=0.15)

        return frame


# ─── Main Loop ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Traffic AI - Live Video Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python live_inference.py --source 0                          # Webcam
  python live_inference.py --source "https://youtu.be/xxx"     # YouTube
  python live_inference.py --source traffic_video.mp4          # File
        """
    )
    parser.add_argument(
        "--source", type=str, default="0",
        help="Video source: 0 for webcam, YouTube URL, or file path"
    )
    parser.add_argument(
        "--backend", type=str, default="http://localhost:5000",
        help="Backend API URL (default: http://localhost:5000)"
    )
    parser.add_argument(
        "--skip-frames", type=int, default=2,
        help="Process every Nth frame for speed (default: 2)"
    )
    parser.add_argument(
        "--resize", type=int, default=640,
        help="Resize frame width for faster inference (default: 640)"
    )
    parser.add_argument(
        "--device", type=str, default="",
        help="Device: '' for auto, 'cpu', 'cuda'"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run without OpenCV display window (headless mode)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n🚦 Smart Traffic AI - Live Video Inference")
    print("=" * 50)

    # ── Determine video source ──
    source = args.source

    if source.isdigit():
        # Webcam
        source = int(source)
        print(f"📷 Source: Webcam {source}")
    elif is_youtube_url(source):
        # YouTube
        print(f"📺 Source: YouTube Video")
        source = get_youtube_stream_url(source)
    else:
        # File path
        if not os.path.exists(source):
            print(f"❌ Video file not found: {source}")
            sys.exit(1)
        print(f"🎬 Source: Video File ({source})")

    # ── Open video stream ──
    print(f"\n📡 Opening video stream...")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Failed to open video source!")
        print("   If using webcam, make sure no other app is using it.")
        print("   If using YouTube, the URL may have expired. Try again.")
        sys.exit(1)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"   Resolution: {frame_width}x{frame_height}")
    print(f"   Video FPS: {video_fps:.1f}")

    # ── Initialize AI engine ──
    engine = LiveInferenceEngine(
        backend_url=args.backend,
        device=args.device,
    )

    print(f"\n{'='*50}")
    print(f"🟢 LIVE INFERENCE STARTED!")
    print(f"   Processing every {args.skip_frames} frame(s)")
    print(f"   Resize width: {args.resize}px")
    print(f"   Backend: {args.backend}")
    print(f"   Press 'Q' to quit")
    print(f"{'='*50}\n")

    # ── Main processing loop ──
    frame_idx = 0
    last_results = None
    fps_timer = time.time()
    fps_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # Video ended or stream lost
                print("\n📼 Video stream ended.")
                # For video files, loop back to start
                if not isinstance(source, int) and not is_youtube_url(str(source)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame_idx += 1

            # Resize for faster processing
            if args.resize and frame.shape[1] > args.resize:
                scale = args.resize / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale)

            # Only process every Nth frame (skip others for speed)
            if frame_idx % args.skip_frames == 0:
                last_results = engine.process_frame(frame)
                engine.frame_count += 1

            # Draw overlay on frame
            if last_results:
                display_frame = engine.draw_overlay(frame, last_results)

                # Send to backend in a background thread with the image
                import base64
                _, buffer = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                frame_base64 = base64.b64encode(buffer).decode('utf-8')

                threading.Thread(
                    target=engine.send_to_backend,
                    args=(last_results, frame_base64),
                    daemon=True,
                ).start()

                # Show the annotated frame if not headless
                if not args.no_display:
                    cv2.imshow("Smart Traffic AI - Live", display_frame)

                # Check for quit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # Q or Escape
                    print("\n🛑 User pressed quit.")
                    break
            elif args.no_display and last_results:
                # Headless mode: just print stats
                if frame_idx % 30 == 0:
                    c = last_results["vehicle_counts"]
                    print(
                        f"Frame {frame_idx}: "
                        f"N={c['north']} S={c['south']} E={c['east']} W={c['west']} | "
                        f"Total={last_results['total_vehicles']} | "
                        f"Emergency={last_results['emergency']} | "
                        f"Accident={last_results['accident']} | "
                        f"FPS={engine.fps:.1f}"
                    )

    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user.")
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"\n📊 Session Summary:")
    print(f"   Frames processed: {engine.frame_count}")
    print(f"   Average FPS: {engine.fps:.1f}")
    print(f"\n✅ Live inference session ended.")


if __name__ == "__main__":
    main()
