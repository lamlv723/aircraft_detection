import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import numpy as np

# Download the model weights from Hugging Face Hub
print("Downloading model...")
model_path = hf_hub_download(
    repo_id="Javvanny/yolov8m_flying_objects_detection",
    filename="yolov8m/weights/best.pt"
)

print("Loading model...")
# Load the YOLO model
model = YOLO(model_path)

# Translate Russian class names to English so the font renders correctly
model.model.names = {
    0: 'UAV Copter',
    1: 'Airplane',
    2: 'Helicopter',
    3: 'Bird',
    4: 'UAV Airplane'
}

url = "https://stream-5gw.1000eyes.de/cupertino/hamDDFB28.stream/chunklist_w1306918765.m3u8"
print(f"Connecting to video stream: {url}")
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Starting inference... Press 'ESC' or 'q' to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of stream or failed to grab frame.")
        break

    # Run inference on the current frame
    results = model(frame, verbose=False)
    
    # results[0].plot() returns a numpy array (BGR format)
    # which is exactly what OpenCV expects.
    res_frame = results[0].plot()
    
    cv2.imshow("Flying Objects Detection Stream", res_frame)
    
    # Press 'q' or 'ESC' to exit
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
