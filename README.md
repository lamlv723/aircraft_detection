# Flying Objects Detection (YOLOv8)

This is a Gradio-based web application for detecting flying objects (like planes, drones, etc.) in images using the pre-trained `Javvanny/yolov8m_flying_objects_detection` YOLOv8 model from Hugging Face Hub.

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
   This will install `ultralytics`, `huggingface_hub`, `gradio`, `opencv-python`, and `pillow`.

## Running the Application

1. **Start the Gradio app**:
   ```bash
   python app.py
   ```
   *Note: The first time you run the application, it will download the model weights from the Hugging Face Hub.*

2. **Open your browser**:
   Once the server starts, it will print a local URL to the terminal (typically `http://127.0.0.1:7860`). Open this URL in your web browser.

3. **Usage**:
   - Upload an image containing the sky, planes, or drones via the "Upload an Image" box.
   - The app will automatically run the YOLO inference.
   - The result will be displayed with bounding boxes around the detected flying objects.
