# ✍️ AirWrite CV — Touchless Educational Handwriting Suite

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-1.0.0%20Tasks-FF6F00?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/ONNX-Runtime%20Engine-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
</p>

<p align="center">
  <strong>Air-Writing • Computer Vision • Touchless Air-Navigation • Educational Game Suite</strong>
</p>

<p align="center">
  An interactive computer-vision desktop app for children that turns any webcam into a virtual handwriting canvas. Control the entire application hands-free, trace letter guides, solve spelling puzzles, and answer math challenges in the air!
</p>

<p align="center">
  <a href="#-key-features">Key Features</a> •
  <a href="#-game-modes">Game Modes</a> •
  <a href="#-gesture-controls">Gesture Controls</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-quick-start">Quick Start</a>
</p>

---

## 🌟 Key Features

* 🖥️ **Touchless Air GUI Navigation**: Navigate the entire desktop menu hands-free. Hover your index fingertip over menu buttons to trigger an animated 1.2s dwell progress ring or pinch gesture to select.
* ✍️ **Virtual Pen & Smoothed Canvas Engine**: Draws continuous, high-definition antialiased ink in the air. Built-in **Exponential Moving Average (EMA)** coordinate filtering (`alpha=0.55`) eliminates hand jitter, while a **4-frame grace period buffer** prevents broken lines during brief tracking loss.
* ✋ **Dynamic Open Palm Air Eraser**: Showing an open palm activates a circular air-blackboard eraser that wipes ink clean wherever your palm moves.
* 🤖 **Deep Learning Inference**: Fast CNN character recognition engine exported to ONNX Runtime for instant `<5ms` handwriting classification.

---

## 🎮 Interactive Educational Game Modes

### 1. 🌟 Mode 1: Dotted Guide Template Tracing
* Displays dotted letter template outlines (A-Z) with animated stroke order guidance.
* Evaluates tracing accuracy % using contour overlap metrics and awards **3-star rating rewards (⭐⭐⭐)** upon completion.

### 2. 🧩 Mode 2: Missing Letter Puzzles
* Shows illustration cards (e.g., 🍎 *Apple*) with missing letter prompts (`A P _ L E`).
* The child writes the missing letter in the air, which is classified by the ONNX CNN engine for instant **True/False** feedback and sound effects.

### 3. 🧮 Mode 3: Air Math Challenge
* Generates arithmetic equation prompts (e.g., `5 + 3 = ?`).
* The child writes the numerical result in the air, which is evaluated in real time with streak multiplier scores.

---

## 🖐️ Gesture Controls

| Gesture Pose | System State | Color Indicator | Action |
| :--- | :--- | :--- | :--- |
| ☝️ **Index Finger Up** | `DRAWING` | 🟢 Mint Green | Draws white ink in the air following index fingertip |
| ✊ **Fist (Closed Hand)** | `FINISHED` | 🟧 Orange / Cyan | Finishes stroke / triggers recognition evaluation |
| 🖐️ **Open Palm** | `ERASING` | 🔵 Cyan / Blue | Active air eraser wiping ink inside circular palm radius |
| ☝️ **Air Cursor Hover** | `NAVIGATION` | 🟡 Yellow Ring | Move fingertip over GUI menu buttons to select hands-free |

---

## 🏗️ System Architecture

```text
                               Webcam Stream
                                     │
                                     ▼
             MediaPipe Hand Landmarker (21 Joint Landmarks)
                                     │
                                     ▼
                Touchless Air-Navigation GUI Menu Router
                     (Hover Dwell Ring / Air Click)
                                     │
                                     ▼
               Gesture State Machine (Debounced + Smoothed)
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
        ▼                            ▼                            ▼
  Index Finger Up                Open Palm                    Fist / Closed
 (`GestureState.DRAWING`)     (`GestureState.ERASING`)     (`GestureState.FINISHED`)
        │                            │                            │
        ▼                            ▼                            ▼
  Virtual Pen Engine           Air Eraser Engine            Stroke Bounding Crop
 (EMA Filter + Grace Buffer)  (Circular Palm Radius)       (28x28 Tensor Format)
        │                                                         │
        └────────────────────────────┬────────────────────────────┘
                                     │
                                     ▼
                           ONNX CNN Predictor
                                     │
       ┌─────────────────────────────┼─────────────────────────────┐
       │                             │                             │
       ▼                             ▼                             ▼
Mode 1: Dotted Tracing     Mode 2: Missing Letters        Mode 3: Air Math
(Accuracy % & Stars)       (Image Prompt + Checkmark)     (Equation + Numeric Score)
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.13 | Core Application Logic |
| **Computer Vision** | OpenCV | Video Capture, Canvas Blending & Image Processing |
| **Hand Tracking** | MediaPipe 1.0.0 Tasks API | 21 Joint Landmark Extraction & Multi-Hand Tracking |
| **Machine Learning** | PyTorch + CUDA 12.6 | CNN Architecture Training (EMNIST Dataset) |
| **Inference Engine** | ONNX Runtime | High-Speed CPU/GPU Character Classification |
| **GUI & HUD** | Custom Touchless Air-HUD | Glassmorphic Menu & Real-Time Feedback Overlay |
| **Testing** | PyTest | Automated Modular Unit Testing |

---

## ⚡ Quick Start

### 1. Clone & Set Up Environment

```powershell
# Clone Repository
git clone https://github.com/ahmedkamal14/AirWrite-CV.git
cd AirWrite-CV

# Activate Virtual Environment (Windows)
.\env\Scripts\activate
```

### 2. Run Application

```powershell
.\env\Scripts\python.exe src/main.py
```

### 3. Run Automated Tests

```powershell
.\env\Scripts\python.exe -m pytest tests/ -v
```

---

## 📂 Project Structure

```text
AirWrite-CV/
│
├── src/
│   ├── main.py            # Executable Application Entry Point
│   ├── camera.py          # CameraStream Pipeline & HUD Overlay
│   ├── hand_tracker.py    # MediaPipe Tasks API Tracker Module
│   ├── gesture.py         # GestureClassifier & Debounced FSM
│   ├── canvas.py          # VirtualCanvas Engine (EMA Smoothing & Air Eraser)
│   └── config.py          # System Configuration & Color Tokens
│
├── models/
│   └── hand_landmarker.task  # MediaPipe Tasks Model Bundle
│
├── tests/
│   ├── test_camera.py     # Camera Pipeline Unit Tests
│   ├── test_hand_tracker.py # Hand Tracking Unit Tests
│   ├── test_gesture.py    # Gesture FSM Unit Tests
│   └── test_canvas.py     # Canvas & Air Eraser Unit Tests
│
├── Computer_Vision_Handwriting_Project_Roadmap_Interactive.html # Interactive Roadmap
├── requirements.txt       # Project Dependencies
└── README.md              # Documentation
```

---

## 👨‍💻 Author

**Ahmed Kamal**  
*Computer Engineering Student — Cairo University*

---

## 📄 License

This project is licensed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
