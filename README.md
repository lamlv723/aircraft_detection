# Flying Objects Detection (YOLOv8)

This is an OpenCV-based Python application for detecting flying objects (like planes, drones, etc.) in real-time streaming video using the pre-trained `Javvanny/yolov8m_flying_objects_detection` YOLOv8 model from Hugging Face Hub.

## Prerequisites

- Python 3.8 or higher (tested on Python 3.x)

## Setup Instructions

1. **Navigate to the project directory**:
   ```bash
   cd aircraft_detection
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   # venv\Scripts\activate   # On Windows
   ```

3. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   This will install `ultralytics`, `huggingface_hub`, `opencv-python`, and `numpy`.

## Running the Application

1. **Run the script**:
   ```bash
   python app.py
   ```
   *Note: The first time you run the application, it will download the model weights from the Hugging Face Hub.*

2. **Usage**:
   - The script will automatically connect to the pre-configured video stream URL.
   - A new video window titled "Flying Objects Detection Stream" will open locally, showing real-time bounding boxes around detected flying objects.
   - To stop the stream, select the video window and press the `ESC` or `q` key.
