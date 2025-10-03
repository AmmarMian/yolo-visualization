# Educational YOLO Object Detection App

A PyQt6 desktop application that demonstrates real-time object detection using YOLOv8 with educational feature visualizations. This app helps users understand how convolutional neural networks process images for object detection.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyQt6](https://img.shields.io/badge/PyQt6-6.6+-green.svg)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-orange.svg)

## Features

### Real-time Object Detection
- Live webcam processing with YOLOv8n model
- Bounding boxes with class labels and confidence scores
- Adjustable confidence threshold (0.0-1.0)
- ~30 FPS performance target

### Educational Visualizations
- **2x2 Feature Map Grid**: Visualize convolutional layer outputs at different depths
  - 4 independent feature map displays
  - Each with dedicated slider to select layers 0-9
  - Shows how the network processes features from edges to complex objects
  - Vertically resizable to adjust viewing size

- **Probability Chart**: Vertical bar chart showing top 10 class confidences
  - Updates every 500ms to reduce flickering
  - Color-coded visualization
  - Confidence values displayed on bars

### User Interface
- **Dark Mode**: Eye-friendly dark theme
- **Split Layout**: 50-50 resizable split between webcam and visualizations
- **Controls**:
  - Start/Stop webcam button
  - Save current frame with detections
  - Real-time FPS counter
  - Confidence threshold slider
- **Help Dialog**: Information about YOLO architecture and usage

## Installation

### Prerequisites
- Python 3.11 or higher
- Webcam/camera device
- [uv](https://github.com/astral-sh/uv) package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd science_fair
```

2. Install dependencies with uv:
```bash
uv sync
```

This will automatically:
- Create a virtual environment
- Install all required packages (PyQt6, OpenCV, ultralytics, PyTorch, etc.)
- Set up the project

## Usage

### Running the Application

```bash
uv run python main.py
```

On first run, YOLOv8n model (~6MB) will be downloaded automatically.

### Using the App

1. **Start Detection**: Click "Start Webcam" to begin processing
2. **Adjust Confidence**: Use the slider to filter detections (default: 0.25)
3. **Explore Feature Maps**:
   - Use the 4 sliders to select different convolutional layers (0-9)
   - Drag the splitter to resize feature map display
   - Early layers (0-3) show edges and simple patterns
   - Middle layers (4-6) show textures and parts
   - Late layers (7-9) show complex object features
4. **View Probabilities**: Check the bar chart for detection confidence across classes
5. **Save Frames**: Click "Save Frame" to export current detection results
6. **Get Help**: Use Help → About YOLO for more information

## Project Structure

```
science_fair/
├── main.py                    # Application entry point
├── main_window.py             # Main UI window and layout
├── yolo_detector.py           # YOLO wrapper with feature extraction
├── video_thread.py            # Webcam processing thread
├── visualization_widgets.py   # Custom PyQt6 widgets
├── pyproject.toml            # Project dependencies
└── README.md                 # This file
```

## Architecture

### Components

**YOLODetector** (`yolo_detector.py`)
- Wraps ultralytics YOLOv8 model
- Registers forward hooks on convolutional layers
- Extracts and visualizes intermediate feature maps
- Returns detections with bounding boxes and probabilities

**VideoThread** (`video_thread.py`)
- QThread for non-blocking webcam processing
- Handles frame capture and YOLO inference
- Emits signals for frame updates, detections, and feature maps
- Targets 30 FPS with automatic frame rate control

**VisualizationWidgets** (`visualization_widgets.py`)
- `FeatureMapWidget`: Displays conv layer outputs as heatmaps
- `ProbabilityBarChart`: Matplotlib-based vertical bar chart
- Throttled updates to prevent UI flickering

**MainWindow** (`main_window.py`)
- Split-pane layout with resizable sections
- Dark mode styling
- Connects all components via Qt signals/slots

## Educational Value

This application demonstrates:

1. **Feature Hierarchy**: How CNNs build up from simple to complex features
2. **Layer Visualization**: What different network depths "see"
3. **Detection Confidence**: Relationship between features and predictions
4. **Real-time Processing**: How modern object detection achieves speed

Perfect for:
- Computer vision courses
- Deep learning education
- Neural network demonstrations
- Understanding YOLO architecture

## Technical Details

### Dependencies
- **PyQt6**: GUI framework
- **OpenCV**: Webcam capture and image processing
- **ultralytics**: YOLOv8 implementation
- **PyTorch**: Deep learning backend
- **matplotlib**: Chart visualization
- **numpy**: Array operations

### Performance
- Model: YOLOv8n (nano) for speed
- Input: 640x640 resized frames
- Target: ~30 FPS on modern hardware
- Feature extraction: 10 convolutional layers

### Customization

**Change YOLO Model:**
```python
# In yolo_detector.py
self.model = YOLO('yolov8s.pt')  # Use small, medium, or large
```

**Adjust Update Frequency:**
```python
# In visualization_widgets.py ProbabilityBarChart
self.update_delay = 1.0  # 1 second delay
```

**Modify Layer Count:**
```python
# In yolo_detector.py _register_hooks()
if layer_count < 15:  # Extract 15 layers instead of 10
```

## Troubleshooting

**Webcam not detected:**
- Check camera permissions
- Try different camera index in `VideoThread(camera_index=1)`

**Low FPS:**
- Reduce frame size in `video_thread.py`
- Use smaller YOLO model (yolov8n)
- Lower confidence threshold

**Feature maps not showing:**
- Ensure objects are detected first
- Check layer slider values
- Wait for first inference to complete

## License

This project is for educational purposes.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PyQt6 Documentation](https://www.riverbankcomputing.com/static/Docs/PyQt6/)
- [OpenCV](https://opencv.org/)
