# Educational YOLO Object Detection App with PyQt6

Create a PyQt6 desktop application for educational purposes that demonstrates YOLO object detection with real-time feature visualization.

## Core Requirements

### 1. Main Window Layout
- **Left side (50% width)**: Webcam feed with YOLO detection overlays
  - Display live webcam input
  - Draw bounding boxes around detected objects
  - Label each box with class name and confidence score
  
- **Right side (50% width)**: Educational visualization panel with:
  - **Top section**: Two feature visualization displays side by side
    - Left: "Real-time feature 1" - convolutional layer output visualization
    - Right: "Real-time feature 2" - another layer output visualization
    - Each has a slider above to select which layer to visualize (e.g., layer 1-10)
  - **Middle section**: Class probability bar chart
    - Horizontal bars showing top 10 class probabilities
    - Display for ALL currently detected objects (not just one)
    - Class names labeled below/beside each bar
  - **Bottom section**: Detection summary cards (3+ cards in a row)
    - One card per detected object showing:
      - "Detection object N"
      - Class name
      - Bounding box position (x, y, width, height)
    - Dynamically update based on current detections

### 2. Technical Implementation

**YOLO Model:**
- Use YOLOv8 from ultralytics library (`pip install ultralytics`)
- Load a pre-trained model (yolov8n.pt for speed)
- Run inference on webcam frames in real-time

**Webcam Integration:**
- Use OpenCV (cv2.VideoCapture) for webcam access
- Target ~30 FPS processing
- Convert frames for PyQt display using QPixmap

**Feature Visualization:**
- Hook into YOLO model's intermediate layers
- Extract feature maps from convolutional layers
- Visualize using heatmap/grayscale representation
- Make layers selectable via sliders (suggest layers at different depths: early, middle, late)

**UI Components:**
- Use QSlider for layer selection
- Use custom QPainter or matplotlib embedded widget for bar charts
- Use QLabel with styled borders for detection summary cards
- Add a help button (?) that shows a dialog with YOLO architecture diagram

### 3. Additional Features
- Start/Stop webcam button
- FPS counter display
- Confidence threshold slider (0.0-1.0) to filter detections
- Save current frame button
- Dark mode UI styling

### 4. Code Structure
```
main.py - Entry point
yolo_detector.py - YOLO model wrapper with feature extraction
video_thread.py - QThread for webcam processing
visualization_widgets.py - Custom widgets for feature maps and charts
main_window.py - Main PyQt6 window layout
```

### 5. Dependencies
```
PyQt6
opencv-python
ultralytics
torch
torchvision
numpy
matplotlib (for embedded charts)
```

### 6. Important Notes
- Use QThread to avoid blocking the UI during inference
- Resize webcam frames if needed for performance (e.g., 640x640)
- Cache feature maps to avoid recomputing on every slider change
- Handle the case when no objects are detected gracefully
- Add proper error handling for webcam access failures

## Educational Goal
The app should help users understand:
- How YOLO processes images through layers
- What convolutional features look like at different depths
- How object detection confidence relates to classification
- The relationship between feature maps and final predictions

Please implement this as a complete, working application with clean, documented code.
