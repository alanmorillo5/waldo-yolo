import os
from PIL import Image

def clean_png_metadata(directory):
    """Walks through directory and re-saves PNGs to strip duplicate metadata."""
    print("Cleaning PNG metadata...")
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.png'):
                img_path = os.path.join(root, file)
                try:
                    with Image.open(img_path) as img:
                        img.verify() # Explicitly check for truncation/corruption
                    with Image.open(img_path) as img:
                        # Re-saving strips the problematic duplicate chunks
                        img.save(img_path)
                except Exception as e:
                    print(f"Removing corrupted/truncated file {file}: {e}")
                    os.remove(img_path)

if __name__ == "__main__":
    clean_png_metadata("/Users/alanmorillo/waldo/yolo/data")
