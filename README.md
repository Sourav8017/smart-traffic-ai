# 🚦 Smart Traffic Management & Accident Detection AI System

Welcome to the **Smart Traffic AI System**! This project is a comprehensive, AI-powered solution for modern traffic intersection management. It uses deep learning to monitor traffic lanes, control traffic lights dynamically, and provide emergency and accident response capabilities all visualized on a sleek real-time web dashboard.

---

## 🌟 Key Features

### 1. 🚗 Vehicle Detection & Counting (YOLOv8)
- **What it does:** Uses a state-of-the-art YOLOv8 object detection model to identify vehicles (cars, trucks, buses, motorcycles) in real-time video feeds.
- **Function:** Counts the exact number of vehicles waiting in each lane (North, South, East, West) at a 4-way intersection.

### 2. 🚑 Emergency Vehicle Priority (ResNet18 CNN)
- **What it does:** Uses a fine-tuned ResNet18 convolutional neural network (CNN) trained with custom data augmentation to classify vehicles cropped from the video feed.
- **Function:** If an ambulance or fire truck is detected in a specific lane, the system immediately flags that lane as a "Priority Lane" and forces its traffic light to turn **GREEN** to let the emergency vehicle pass.

### 3. 💥 Accident Detection (ResNet18 CNN)
- **What it does:** Another custom-trained ResNet18 model monitors the overall intersection frame for visual signs of traffic collisions. It uses temporal smoothing over multiple frames to prevent false alarms.
- **Function:** If an accident is confirmed, all traffic lights turn **RED** to halt traffic and prevent multi-car pileups, while triggering a dashboard alert.

### 4. 🚦 Intelligent Signal Controller
- **What it does:** Replaces traditional fixed-timer traffic lights with a dynamic state machine.
- **Function:** Continuously compares the vehicle counts across lanes and gives the green light to the lane with the highest traffic density. It also handles the priority overrides for emergencies and accidents smoothly.

### 5. 💻 Real-Time Glassmorphism Dashboard
- **What it does:** A beautiful, dark-themed responsive web dashboard built with vanilla JavaScript, HTML, and CSS.
- **Function:** Polls the backend every second to display the animated traffic light states, real-time lane statistics (counts), a history log of signal changes, and critical popup alerts.

### 6. 🎥 Live Video Feed Integration
- **What it does:** The custom `live_inference.py` script captures video from your webcam, a local file, or directly streams from a **YouTube URL**.
- **Function:** It runs all AI models simultaneously, draws bounding boxes and status text on the video frames, compresses them into Base64 format, and streams the live annotated video directly into the web dashboard!

---

## 🏗️ System Architecture

The project is split into three main components:

1. **AI Inference Engine (`live_inference.py` & `/detection`)**: Processes the video, runs PyTorch/Ultralytics models, and sends JSON data + encoded image frames to the backend.
2. **Flask Backend API (`backend/app.py`)**: Acts as the brain. It runs the `SignalController`, stores the system state, and serves the REST APIs.
3. **Web Frontend (`dashboard/`)**: The UI that fetches data from the backend and renders it for the end-user.

---

## 📂 Project Structure

```
smart-traffic-ai/
├── dataset_prep/            # Scripts to download and prep images for training
├── training/                # Scripts used to train the customized AI models
├── models/
│   ├── accident_detection/  # Trained weights for accident CNN
│   ├── emergency_detection/ # Trained weights for ambulance CNN
│   ├── yolov8n.pt           # Pre-trained YOLOv8 weights
├── detection/               # Classes for Vehicle, Emergency, and Accident detectors
├── traffic_logic/           # The brains behind lane counting and signal changing
├── backend/
│   └── app.py               # The main Flask server & API routes
├── dashboard/               # HTML, CSS, JS files for the UI
└── live_inference.py        # Master script to run AI on a YouTube video/webcam
```

---

## 🚀 How to Run the System

You can run this project in two modes: **Simulation Mode** (which generates fake traffic data for UI testing) or **Live AI Mode** (which processes a real video feed).

### Mode 1: Simulation Mode (Testing the UI)
If you just want to see the dashboard without running heavy AI models:
1. Open a terminal and navigate to the project directory:
   ```bash
   cd D:\smart_traffic_management\smart-traffic-ai
   ```
2. Start the backend with simulation enabled:
   ```bash
   python backend/app.py
   ```
3. Open `http://localhost:5000` in your web browser.

### Mode 2: Live AI Mode (The Full Experience)
This mode requires two separate terminal windows.

**Terminal 1: Start the Backend (No Simulation)**
```bash
cd D:\smart_traffic_management\smart-traffic-ai
python backend/app.py --no-sim
```

**Terminal 2: Start the Live Inference Engine**
Run the AI against a YouTube traffic video, and send the video feed silently (`--no-display`) to the dashboard:
```bash
cd D:\smart_traffic_management\smart-traffic-ai
python live_inference.py --source "https://www.youtube.com/watch?v=MNn9qKG2UFI" --skip-frames 5 --resize 480 --no-display
```
*(You can also use `--source 0` for your webcam, or `--source path/to/video.mp4`)*

Finally, open `http://localhost:5000` in your browser. Click the **"🎬 Show Live Feed"** button to see the AI processing the video live!

---

## 🛠️ Technologies Used
- **AI/ML:** PyTorch, Torchvision, Ultralytics YOLOv8, OpenCV
- **Backend:** Python, Flask, Flask-CORS, Requests
- **Frontend:** HTML5, CSS3 (Glassmorphism), Vanilla JavaScript User Interfaces
- **Video Processing:** yt-dlp (for YouTube streams)
