"""
AI-Based Helmet Detection System - Test Script (Image by Image)
Saintgits College IEEE Project
Run: python test.py
Controls: Close window = next image
"""

from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os

if __name__ == '__main__':
    MODEL_PATH  = r"runs\detect\helmet_detection\round13\weights\best.pt"
    TEST_FOLDER = r"test\images"
    CONF        = 0.5

    model = YOLO(MODEL_PATH)

    # Get all images
    exts   = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    images = [f for f in os.listdir(TEST_FOLDER) if f.lower().endswith(exts)]
    total  = len(images)

    if total == 0:
        print("❌ No images found in test/images folder!")
        exit()

    print(f"✅ Found {total} images")
    print("Close each window to go to the next image\n")

    for idx, img_file in enumerate(images):
        img_path = os.path.join(TEST_FOLDER, img_file)

        # Run detection
        results = model(img_path, conf=CONF, verbose=False)[0]

        # Get annotated numpy array (BGR) → convert to PIL
        annotated_bgr = results.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]   # BGR → RGB
        pil_img = Image.fromarray(annotated_rgb)

        # Draw overlay text
        draw = ImageDraw.Draw(pil_img)
        names          = [model.names[int(c)] for c in results.boxes.cls]
        with_helmet    = names.count("With Helmet")
        without_helmet = names.count("Without Helmet")

        info  = f"Image {idx+1}/{total}: {img_file}"
        stats = f"With Helmet: {with_helmet}  |  Without Helmet: {without_helmet}"

        draw.text((10, 8),  info,  fill=(255, 255, 255))
        draw.text((10, 28), "Close window to go to next image", fill=(180, 180, 180))
        draw.text((10, pil_img.height - 24), stats, fill=(0, 255, 136))

        # Show — blocks until user closes window
        pil_img.show(title=f"[{idx+1}/{total}] {img_file}")

        print(f"[{idx+1}/{total}] {img_file} → With: {with_helmet} | Without: {without_helmet}")
        input("Press ENTER for next image (or Ctrl+C to quit)...")

    print("\n✅ Done reviewing all images!")