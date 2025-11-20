import os
import cv2
import requests
import numpy as np
from ultralytics import YOLO
from rembg import remove
from PIL import Image

INPUT_FOLDER = "input_images"
OUTPUT_FOLDER = "output_images"

CONTEXT_PADDING = 0.60

PAD_TOP    = 0.18
PAD_SIDE   = 0.12
PAD_BOTTOM = -0.06

MODEL_NAME = "yolov8n-face.pt"
MODEL_URL = "https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.pt"

def check_model():
    if not os.path.exists(MODEL_NAME):
        print(f"Model not found. Downloading {MODEL_NAME}...")
        response = requests.get(MODEL_URL, stream=True)
        with open(MODEL_NAME, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024):
                f.write(chunk)

def process_images():
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        print("Check input folder.")
        return
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    check_model()
    
    print("Loading AI...")
    model = YOLO(MODEL_NAME)
    
    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    print(f"Refining {len(files)} images...")

    for filename in files:
        file_path = os.path.join(INPUT_FOLDER, filename)
        out_path = os.path.join(OUTPUT_FOLDER, f"{os.path.splitext(filename)[0]}.png")
        
        try:
            img = cv2.imread(file_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            results = model(img, verbose=False)[0]
            if not results.boxes:
                continue

            faces = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                faces.append((x1, y1, x2, y2))
            faces.sort(key=lambda f: (f[2]-f[0]) * (f[3]-f[1]), reverse=True)
            fx1, fy1, fx2, fy2 = faces[0]
            fw, fh = fx2 - fx1, fy2 - fy1

            pad_w_ctx = int(fw * CONTEXT_PADDING)
            pad_h_ctx = int(fh * CONTEXT_PADDING)
            
            cx1 = max(0, fx1 - pad_w_ctx)
            cy1 = max(0, fy1 - pad_h_ctx)
            cx2 = min(img_w, fx2 + pad_w_ctx)
            cy2 = min(img_h, fy2 + pad_h_ctx)
            
            context_crop = img[cy1:cy2, cx1:cx2]
            
            context_crop_rgb = cv2.cvtColor(context_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(context_crop_rgb)
            clean_bg_img = remove(pil_img)

            rel_x1 = fx1 - cx1
            rel_y1 = fy1 - cy1
            rel_x2 = rel_x1 + fw
            rel_y2 = rel_y1 + fh

            cut_y1 = max(0, rel_y1 - int(fh * PAD_TOP))
            cut_y2 = min(clean_bg_img.height, rel_y2 + int(fh * PAD_BOTTOM))
            
            cut_x1 = max(0, rel_x1 - int(fw * PAD_SIDE))
            cut_x2 = min(clean_bg_img.width, rel_x2 + int(fw * PAD_SIDE))

            final_face = clean_bg_img.crop((cut_x1, cut_y1, cut_x2, cut_y2))
            final_face.save(out_path)
            print(f"Saved: {filename}")

        except Exception as e:
            print(f"Error {filename}: {e}")

    print("Done.")

if __name__ == "__main__":
    process_images()
