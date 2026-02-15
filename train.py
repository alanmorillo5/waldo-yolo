from ultralytics import YOLO

if __name__ == "__main__":
    # Load the YOLOv8n (nano) model
    model = YOLO("yolov8n.pt") 

    # Train the model
    results = model.train(
        data="data.yaml", 
        epochs=100,      # Number of training rounds
        imgsz=640,       # Image size (standard for YOLO)
        device='mps',    # Use Apple Silicon GPU
        batch=16         # Adjust this (e.g., 8, 16, 32) based on your Mac's RAM
    )
