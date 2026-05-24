import gradio as gr
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from PIL import Image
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

def predict(image):
    # The model expects a PIL image or numpy array
    # Run inference
    results = model(image)
    
    # Extract the resulting image with bounding boxes
    # results[0].plot() returns a numpy array (BGR format)
    res_image = results[0].plot()
    
    # Convert BGR to RGB for PIL/Gradio
    # YOLO returns BGR but gradio expects RGB (or PIL Image)
    res_image_rgb = res_image[..., ::-1]
    
    return Image.fromarray(res_image_rgb)

# Create a Gradio Interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Image(type="pil", label="Detected Flying Objects"),
    title="Flying Objects Detection (YOLOv8)",
    description="This is a quick demo for the `Javvanny/yolov8m_flying_objects_detection` model. Upload an image of the sky, planes, or drones to see the detection in action.",
    examples=[]
)

if __name__ == "__main__":
    iface.launch()
