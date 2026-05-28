from ultralytics import YOLO
from pathlib import Path

def train_bird_classifier():
    # 1. Setup paths relative to this script
    SCRIPT_DIR = Path(__file__).resolve().parent
    DATA_DIR = SCRIPT_DIR.parent / "dataPath"
    
    print(f"Looking for dataset at: {DATA_DIR.resolve()}")
    
    # 2. Load a pre-trained YOLO classification model
    # 'yolov8n-cls.pt' is the smallest/fastest nano model, great for MacBooks.
    # If you want a more accurate model later, you can use 'yolov8m-cls.pt' (medium).
    model = YOLO("yolov8n-cls.pt")

    # 3. Train the model
    # For classification, you pass the directory path directly instead of a YAML file.
    model.train(
        data=str(DATA_DIR.resolve()), # Path to your 'dataPath' folder
        epochs=50,                    # Number of training loops
        imgsz=640,                    # Standard YOLO image size
        device="mps",                 # Force CPU execution on MacBook (use "mps" if on Apple Silicon M1/M2/M3)
        workers=4,                    # Keeps computer stable during processing
        project="Bird-Age-Sex",       # Name of the output folder
        name="yolov8_run1"            # Name of this specific training run
    )

if __name__ == "__main__":
    train_bird_classifier()