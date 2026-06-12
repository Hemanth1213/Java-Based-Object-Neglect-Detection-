# 🔴 Real-Time Object Neglect Detection — Java Edition

**BTech Final Year Project**  
Conversion of the Python (Streamlit + DeepSORT + YOLOv8) project to a fully
Java-based desktop application using **JavaFX + OpenCV + DJL**.

---

## Architecture Mapping (Python → Java)

| Python Component | Java Equivalent |
|---|---|
| `app.py` (Streamlit UI) | `ui/MainWindow.java` (JavaFX) |
| `core/neglect_logic.py` | `core/NeglectDetector.java` |
| `core/tracker_utils.py` | `tracking/DeepSortTracker.java` |
| `deep_sort_realtime/deep_sort/kalman_filter.py` | `tracking/KalmanTrack.java` |
| `explainable_ai/saliency.py` | `ai/SaliencyMapGenerator.java` |
| `ultralytics YOLO` | `ai/DjlYoloEngine.java` (DJL + ONNX) |
| `cv2.VideoCapture` | `org.opencv.videoio.VideoCapture` |
| FastAPI backend | Embedded in `service/DetectionPipeline.java` |

---

## Project Structure

```
src/main/java/com/neglectdetection/
├── MainApp.java                    # JavaFX entry point
├── model/
│   ├── DetectedObject.java         # Detection data model
│   └── NeglectAlert.java           # Alert event model
├── core/
│   └── NeglectDetector.java        # Owner-Object neglect logic
├── tracking/
│   ├── KalmanTrack.java            # Single-object Kalman tracker
│   └── DeepSortTracker.java        # Multi-object DeepSORT tracker
├── ai/
│   ├── SaliencyMapGenerator.java   # Visual attention / XAI overlays
│   └── DjlYoloEngine.java          # YOLOv8 inference via DJL + ONNX
├── service/
│   └── DetectionPipeline.java      # Full per-frame pipeline
├── ui/
│   └── MainWindow.java             # JavaFX dashboard UI
└── util/
    └── NeglectDetectorTest.java    # Smoke test
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| JDK | 17+ | Use OpenJDK 17 or 21 |
| Maven | 3.9+ | Build tool |
| OpenCV | 4.9 | Auto-downloaded via Maven (openpnp) |
| DJL | 0.27 | Deep Java Library |
| JavaFX | 21 | UI framework |

---

## Quick Start

### 1. Clone / unzip the project
```bash
cd java-neglect-detection
```

### 2. Export YOLOv8 model (do this once, on a machine with Python)
```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx
mv yolov8n.onnx models/
```

### 3. Build
```bash
mvn clean package -DskipTests
```

### 4. Run
```bash
mvn javafx:run
# OR
java --module-path /path/to/javafx-sdk/lib \
     --add-modules javafx.controls,javafx.fxml \
     -jar target/object-neglect-detection-1.0.0.jar
```

---

## Switching from StubYoloEngine → Real DJL Inference

In `ui/MainWindow.java`, change:
```java
// BEFORE (stub — no model needed)
new DetectionPipeline(new StubYoloEngine())

// AFTER (real YOLOv8 ONNX model)
new DetectionPipeline(new DjlYoloEngine("models/yolov8n.onnx", 640, 640))
```

---

## How the Neglect Algorithm Works

```
Per frame:
  ┌─────────────────────────────────────────────────┐
  │  1. YOLOv8 detects persons + bags               │
  │  2. DeepSORT assigns persistent track IDs       │
  │  3. NeglectDetector.assignOwners()              │
  │     → nearest person = owner of each bag        │
  │     → if dist(bag, owner) < 120px → owner nearby│
  │  4. NeglectDetector.checkNeglect()              │
  │     → timer starts when owner leaves            │
  │     → ALERT if timer > 5 seconds                │
  │  5. SaliencyMapGenerator overlays attention map │
  │     on neglected bag region (XAI explanation)   │
  └─────────────────────────────────────────────────┘
```

---

## Key Java Design Decisions

- **No Python dependency** — everything runs in JVM.
- **OpenCV Java** (`org.openpnp:opencv`) wraps the native C++ library, giving identical
  `VideoCapture`, `Mat`, `Imgproc` APIs to the Python `cv2` calls.
- **DJL** (Deep Java Library by Amazon) runs the ONNX-exported YOLOv8 model; it
  handles preprocessing (resize/normalise) and postprocessing (NMS) internally.
- **JavaFX** replaces Streamlit — provides dark-themed desktop UI with live video
  rendering, alert log, and settings panel.
- **DeepSORT tracker** is re-implemented from scratch in Java (`KalmanTrack` +
  `DeepSortTracker`) matching the Python `deep_sort_realtime` library logic:
  Kalman predict → IoU Hungarian matching → track lifecycle management.
- **SaliencyMapGenerator** uses OpenCV's `Sobel` and `GaussianBlur` — no PyTorch
  required — to replicate the gradient/attention saliency methods from `saliency.py`.

---

## Alert Output

Every neglect event produces a `NeglectAlert`:
```
[ALERT] Bag #3 neglected 7.2s (dist=312px) at 2026-06-12T14:23:01
```
Alerts appear in the JavaFX alert log panel and can be exported to JSON using Gson.

---

## BTech Report Reference

| Chapter | Covered by |
|---|---|
| Object Detection | `DjlYoloEngine` (YOLOv8 via DJL) |
| Multi-Object Tracking | `DeepSortTracker`, `KalmanTrack` |
| Neglect Logic | `NeglectDetector` |
| Explainable AI | `SaliencyMapGenerator` |
| Real-time System | `DetectionPipeline` |
| UI/UX | `MainWindow` (JavaFX) |

