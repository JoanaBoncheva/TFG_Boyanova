
import os
import time
from PIL import Image
from collections import Counter

img_dir = "parteclasica/classicdata_RGB"

start_time = time.time()
resolutions = []

print(f"Scanning images in: {img_dir} ...")

if os.path.exists(img_dir):
    files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"Found {len(files)} files.")
    
    for i, f in enumerate(files):
        path = os.path.join(img_dir, f)
        try:
            with Image.open(path) as img:
                resolutions.append(img.size)
            if i % 100 == 0:
                print(f"Processed {i} images...")
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    end_time = time.time()
    print(f"Execution took {end_time - start_time:.2f} seconds")
else:
    print(f"Directory not found: {img_dir}")
