# ✍️ AirWrite-CV

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-FF6F00?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/PyTorch-Machine%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<p align="center">
  <strong>Air Writing • Computer Vision • Hand Tracking • Character Recognition</strong>
</p>

<p align="center">
  A computer vision and machine learning system that transforms a webcam into a virtual handwriting canvas, allowing children to write letters in the air using their hand.
</p>

<p align="center">
  <a href="#-demo">Demo</a> •
  <a href="#-features">Features</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

---

## 📌 Overview

**AirWrite-CV** explores the idea of turning a webcam into an interactive handwriting canvas.

Instead of using a physical pen, mouse, or touchscreen, the user uses their **index finger as a virtual pen**. Hand gestures control the writing state, while the tracked finger movement is converted into digital strokes.

After the user finishes writing, the generated character is processed and passed to a handwritten-character recognition model. The predicted character is then displayed through the application interface.

The project combines:

* Real-time hand tracking
* Gesture recognition
* Finger tracking
* Virtual drawing
* Image processing
* Machine learning
* Handwritten-character recognition
* Interactive educational feedback

---

# 🎥 Demo

> 🚧 **The final demo will be added after project completion.**

### Full Demonstration

<p align="center">
  <img src="Demos/demo.gif" alt="AirWrite-CV Demo" width="850">
</p>

### 🎬 Demo Video

<!-- Add your final video/demo link here -->

> **Coming soon...**

---

# 🖼️ Screenshots

> Screenshots will be added as the project reaches its final UI stage.

### Main Interface

<p align="center">
  <img src="Demos/main-interface.png" alt="AirWrite-CV Main Interface" width="850">
</p>

### Hand Tracking

<p align="center">
  <img src="Demos/hand-tracking.png" alt="AirWrite-CV Hand Tracking" width="850">
</p>

### Air Writing

<p align="center">
  <img src="Demos/air-writing.png" alt="AirWrite-CV Air Writing" width="850">
</p>

### Recognition Result

<p align="center">
  <img src="Demos/recognition-result.png" alt="AirWrite-CV Recognition Result" width="850">
</p>

---

# ✨ Features

### 🖐️ Real-Time Hand Tracking

Detect and track the user's hand through a webcam using hand landmarks.

### ☝️ Gesture-Based Interaction

Use natural hand gestures to control the application without a keyboard, mouse, or touchscreen.

| Gesture                  | Action                     |
| ------------------------ | -------------------------- |
| 🖐️ Open Palm            | Ready / Finish writing     |
| ☝️ Index Finger Up       | Activate virtual pen       |
| ✍️ Index Finger Movement | Draw on the virtual canvas |

### 🖊️ Virtual Pen

The index fingertip acts as a virtual pen. Its movement is mapped to the canvas to generate continuous handwriting strokes.

### 🎨 Virtual Canvas

The tracked finger trajectory is converted into digital strokes while applying processing techniques to reduce tracking noise and jitter.

### 🤖 Handwritten Character Recognition

Once the user finishes writing, the generated character is processed and passed to a machine-learning model for classification.

### 🎯 Educational Potential

The core system provides a foundation for an interactive learning experience featuring:

* Letter practice
* Tracing
* Rewards
* Scores
* Difficulty levels
* Progress tracking
* Personalized exercises

---

# 🧠 How It Works

The complete interaction follows this pipeline:

```text
                       Webcam
                          │
                          ▼
                 ┌─────────────────┐
                 │  Hand Detection │
                 │   & Tracking    │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Gesture Detection│
                 └────────┬────────┘
                          │
                ┌─────────┴─────────┐
                │                   │
                ▼                   ▼
           🖐️ Open Palm       ☝️ Writing Gesture
                │                   │
                │                   ▼
                │            Index Finger
                │              Tracking
                │                   │
                │                   ▼
                │             Virtual Pen
                │                   │
                │                   ▼
                │             Canvas Stroke
                │                   │
                └─────────┬─────────┘
                          │
                          ▼
                   Stroke Processing
                          │
                          ▼
                 Character Preprocessing
                          │
                          ▼
                Handwriting Recognition
                          │
                          ▼
                   Predicted Letter
                          │
                          ▼
                    User Feedback
```

---

# 🏗️ Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                         APPLICATION                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌─────────────┐                                           │
│   │   Webcam    │                                           │
│   └──────┬──────┘                                           │
│          │                                                  │
│          ▼                                                  │
│   ┌───────────────┐                                         │
│   │  Hand Tracker │                                         │
│   └───────┬───────┘                                         │
│           │                                                 │
│           ▼                                                 │
│   ┌──────────────────┐                                      │
│   │ Gesture Detector │                                      │
│   └────────┬─────────┘                                      │
│            │                                                │
│       ┌────┴─────┐                                          │
│       │          │                                          │
│       ▼          ▼                                          │
│   App State   Finger Position                               │
│                    │                                        │
│                    ▼                                        │
│                Canvas                                       │
│                    │                                        │
│                    ▼                                        │
│             Stroke Processor                                │
│                    │                                        │
│                    ▼                                        │
│             Preprocessing                                   │
│                    │                                        │
│                    ▼                                        │
│             ML Classifier                                   │
│                    │                                        │
│                    ▼                                        │
│              UI / Result                                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

# 🔄 Recognition Pipeline

The handwriting-recognition pipeline converts the virtual pen strokes into an image representation suitable for the ML model.

```text
Air-Written Character
        │
        ▼
   Raw Strokes
        │
        ▼
   Bounding Box
        │
        ▼
     Cropping
        │
        ▼
     Centering
        │
        ▼
     Resizing
        │
        ▼
   Normalization
        │
        ▼
  ML Classifier
        │
        ▼
 Predicted Letter
```

A major consideration is the difference between traditional handwriting datasets and characters generated through air-writing.

Traditional handwriting:

```text
Pen + Paper
     ↓
Handwritten Image
     ↓
Dataset
```

AirWrite-CV:

```text
Hand + Camera
     ↓
Finger Trajectory
     ↓
Virtual Stroke
     ↓
Generated Character
```

The project therefore evaluates not only performance on the original dataset, but also performance on characters generated through the actual webcam interface.

---

# 🛠️ Tech Stack

| Layer                | Technology       | Purpose                              |
| -------------------- | ---------------- | ------------------------------------ |
| Language             | **Python**       | Core application                     |
| Computer Vision      | **OpenCV**       | Camera input and image processing    |
| Hand Tracking        | **MediaPipe**    | Real-time hand landmarks             |
| Numerical Processing | **NumPy**        | Coordinates and image operations     |
| Machine Learning     | **PyTorch**      | Character recognition                |
| Dataset Utilities    | **Torchvision**  | Dataset loading and preprocessing    |
| Interface            | **OpenCV**       | Interactive canvas and visualization |
| Version Control      | **Git / GitHub** | Source control                       |

---

# 📂 Project Structure

```text
AirWrite-CV/
│
├── src/
│   ├── main.py
│   │
│   ├── vision/
│   │   ├── hand_detector.py
│   │   ├── gesture_detector.py
│   │   └── finger_tracker.py
│   │
│   ├── drawing/
│   │   ├── canvas.py
│   │   ├── pen.py
│   │   └── strokes.py
│   │
│   ├── recognition/
│   │   ├── preprocessing.py
│   │   ├── model.py
│   │   └── predictor.py
│   │
│   └── ui/
│       └── interface.py
│
├── models/
│   └── .gitkeep
│
├── datasets/
│   └── README.md
│
├── notebooks/
│   └── README.md
│
├── experiments/
│   └── README.md
│
├── tests/
│   └── README.md
│
├── Demos/
│   ├── demo.gif
│   ├── main-interface.png
│   ├── hand-tracking.png
│   ├── air-writing.png
│   ├── recognition-result.png
│   └── confusion-matrix.png
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 🤖 Machine Learning

The initial ML component focuses on handwritten-character classification.

## Dataset Strategy

The project begins with a public handwritten-character dataset to establish a baseline.

Potential datasets include:

* [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset)
* Other handwritten-character datasets
* A custom air-writing dataset

The selected dataset and additional resources will be documented as the project develops.

## Training Pipeline

```text
Dataset
   │
   ▼
Data Exploration
   │
   ▼
Preprocessing
   │
   ▼
Train / Validation / Test Split
   │
   ▼
Baseline Model
   │
   ▼
Training
   │
   ▼
Evaluation
   │
   ▼
Improvement
   │
   ▼
Model Export
   │
   ▼
Real-Time Inference
```

## Evaluation

The model will be evaluated using:

* Accuracy
* Validation accuracy
* Test accuracy
* Confusion matrix
* Per-class performance
* Real-world air-writing samples

---

# 📊 Results

> 🚧 **Results will be added after training and final system evaluation.**

| Metric                         | Result |
| ------------------------------ | -----: |
| Character Recognition Accuracy |    TBD |
| Validation Accuracy            |    TBD |
| Test Accuracy                  |    TBD |
| Real-Time FPS                  |    TBD |
| End-to-End Success Rate        |    TBD |

### Confusion Matrix

<p align="center">
  <img src="Demos/confusion-matrix.png" alt="Character Recognition Confusion Matrix" width="700">
</p>

---

# 🚀 Installation

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AirWrite-CV.git
cd AirWrite-CV
```

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the Application

```bash
python src/main.py
```

> Installation and execution instructions will be updated as the implementation stabilizes.

---

# 🧪 Testing

Testing covers both the computer-vision and machine-learning components.

### Computer Vision

* [ ] Hand detection
* [ ] Hand landmark stability
* [ ] Gesture detection
* [ ] Finger tracking
* [ ] Coordinate mapping
* [ ] Stroke generation

### Robustness

* [ ] Different lighting conditions
* [ ] Different backgrounds
* [ ] Different camera distances
* [ ] Left and right hands
* [ ] Fast movements
* [ ] Slow movements

### Recognition

* [ ] Dataset test set
* [ ] Air-written characters
* [ ] Different writing styles
* [ ] Multiple users
* [ ] Confusion matrix
* [ ] Per-letter performance

---

# 🗺️ Roadmap

## Phase 1 — Computer Vision Foundation

* [x] Project concept
* [ ] Camera integration
* [ ] Hand detection
* [ ] Hand landmark tracking
* [ ] Gesture recognition
* [ ] Index-finger tracking

## Phase 2 — Virtual Writing

* [ ] Virtual canvas
* [ ] Virtual pen
* [ ] Stroke generation
* [ ] Stroke smoothing
* [ ] Character capture
* [ ] Character preprocessing

## Phase 3 — Machine Learning

* [ ] Dataset selection
* [ ] Dataset preprocessing
* [ ] Baseline model
* [ ] Model training
* [ ] Model evaluation
* [ ] Model export
* [ ] Real-time inference

## Phase 4 — Integration

* [ ] Connect CV pipeline to ML model
* [ ] End-to-end character recognition
* [ ] Improve latency
* [ ] Improve recognition accuracy
* [ ] Test complete workflow

## Phase 5 — Educational Experience

* [ ] Child-friendly interface
* [ ] Letter practice
* [ ] Tracing mode
* [ ] Rewards
* [ ] Difficulty levels
* [ ] Progress tracking
* [ ] Parent dashboard

---

# 💡 Future Work

Once the core MVP is stable, AirWrite-CV can be expanded into a more complete educational platform.

### 🎮 Gamification

* ⭐ Stars and rewards
* 🏆 Scores
* 🔥 Practice streaks
* 🎯 Challenges
* 📈 Difficulty levels

### ✏️ Learning Modes

* Alphabet practice
* Number practice
* Shape drawing
* Letter tracing
* Word writing
* Sentence writing

### 🤖 Intelligent Feedback

* Writing quality estimation
* Character similarity scoring
* Mistake detection
* Personalized difficulty
* Adaptive exercises

### 👨‍👩‍👧 Parent Experience

* Learning progress
* Practice history
* Recognition accuracy
* Letters mastered
* Areas needing improvement
* Recommended exercises

### 🌍 Expansion

* Arabic character recognition
* Multiple languages
* Numbers and symbols
* Word recognition
* Sentence recognition

---

# ⚠️ Engineering Challenges

| Challenge                | Possible Approach                |
| ------------------------ | -------------------------------- |
| Hand tracking jitter     | Landmark smoothing               |
| False gesture activation | Gesture state machine            |
| Tracking loss            | Recovery / state reset           |
| Poor lighting            | Robust preprocessing and testing |
| Drawing noise            | Stroke filtering                 |
| Dataset mismatch         | Custom air-writing dataset       |
| Low recognition accuracy | Better preprocessing/data/model  |
| Real-time latency        | Lightweight inference pipeline   |

---

# 🔬 Research Direction

One of the central technical challenges is the **domain gap between conventional handwriting datasets and air-written characters**.

Traditional handwriting datasets typically contain:

```text
Pen + Paper
     ↓
Handwritten Image
     ↓
Dataset
```

While AirWrite-CV produces:

```text
Hand + Camera
     ↓
Finger Trajectory
     ↓
Virtual Stroke
     ↓
Generated Character
```

The project will therefore investigate how preprocessing, stroke representation, model architecture, and potentially custom data collection can improve recognition of air-written characters.

---

# 📚 Resources

### Computer Vision

* [OpenCV Documentation](https://docs.opencv.org/)
* [MediaPipe Documentation](https://ai.google.dev/edge/mediapipe/solutions/guide)
* [NumPy Documentation](https://numpy.org/doc/)

### Machine Learning

* [PyTorch Documentation](https://docs.pytorch.org/)
* [Torchvision Documentation](https://docs.pytorch.org/vision/stable/)

### Dataset

* [EMNIST Dataset — NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset)

> Additional datasets, research papers, and resources will be documented here as the project develops.

---

# 📅 Development Timeline

| Week | Focus                         |
| ---: | ----------------------------- |
|   01 | Project setup + camera        |
|   02 | Hand detection                |
|   03 | Gesture recognition           |
|   04 | Finger tracking               |
|   05 | Virtual pen + canvas          |
|   06 | Stroke processing             |
|   07 | Dataset + ML preprocessing    |
|   08 | Model training                |
|   09 | Model integration             |
|   10 | Evaluation + improvement      |
|   11 | UI + educational features     |
|   12 | Final testing + demonstration |

---

# 🎯 MVP

The first complete version focuses on a reliable end-to-end pipeline:

```text
Webcam
   ↓
Hand Detection
   ↓
Gesture Recognition
   ↓
Index Finger Tracking
   ↓
Virtual Writing
   ↓
Character Capture
   ↓
Image Preprocessing
   ↓
Handwriting Recognition
   ↓
Detected Letter
```

The priority is to make this pipeline work reliably before introducing advanced educational or gamification features.

---

# 🎬 Final Demo Assets

All final demonstration assets will be stored in:

```text
Demos/
```

Recommended structure:

```text
Demos/
├── demo.gif
├── demo.mp4
├── main-interface.png
├── hand-tracking.png
├── air-writing.png
├── recognition-result.png
└── confusion-matrix.png
```

---

# 👨‍💻 Author

**Ahmed Kamal**

Computer Engineering Student — Cairo University

Interested in:

* Machine Learning
* Computer Vision
* Web Development
* Software Engineering
* Game Development

---

# 📌 Project Status

<p align="center">

### 🚧 Currently in Development

</p>

The project is being developed incrementally, starting with the computer-vision foundation and progressing toward a complete air-writing and handwritten-character recognition system.

---

# 📄 License

This project is licensed under the MIT License.

See the [`LICENSE`](LICENSE) file for details.

---

<p align="center">
  <strong>✍️ Write in the air. Let computer vision do the rest.</strong>
</p>
