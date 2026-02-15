from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# 1. Load your custom-trained model
# Replace 'path/to/your/custom_weights.pt' with the actual path to your .pt file
model = YOLO('runs/detect/train/weights/best_ncnn_model')

# 2. Define the source image
# Replace 'path/to/your/image.jpg' with the actual path to your input image
source_image = 'test_images/IMG_4264.jpeg'

# 3. Run inference on the image
# The predict mode handles the entire process: preprocessing, inference, and postprocessing
results = model.predict(source=source_image)

# 4. Process and display results
for result in results:
    # result.boxes contains the detected objects bounding boxes, classes, and confidence scores
    print(f"Detected objects: {len(result.boxes)}", )
    for box in result.boxes:
        print(f"Class: {model.names[int(box.cls[0])]}, Confidence: {box.conf[0]:.2f}, Box coordinates (xyxy): {box.xyxy[0].tolist()}")
    
    # Optionally, visualize the results with the drawn bounding boxes
    # The 'results.plot()' method returns an image with annotations
    im_array = result.plot()
    # Convert the image from BGR (OpenCV format) to RGB (Matplotlib format)
    im_rgb = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
    
    # Display the image using Matplotlib (requires matplotlib installed)
    plt.figure(figsize=(12, 8))
    plt.imshow(im_rgb)
    plt.axis('off') # Hide axis
    plt.show()