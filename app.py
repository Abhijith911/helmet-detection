"""
AI-Based Helmet Detection System - Interactive UI
Saintgits College IEEE Project
Run: python app.py
"""

# pip install gradio ultralytics pillow

import gradio as gr
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os

# ─── CONFIG ────────────────────────────────────────────────────────────────────
# Update this path to your latest best.pt
MODEL_PATH = r"runs\detect\helmet_detection\round13\weights\best.pt"

COLORS = {
    "With Helmet":    "#00FF88",
    "Without Helmet": "#FF3355",
}

# ─── LOAD MODEL ────────────────────────────────────────────────────────────────
print(f"Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("✅ Model loaded!")

# ─── DETECTION FUNCTION ────────────────────────────────────────────────────────
def detect(image, confidence):
    if image is None:
        return None, "No image provided."

    results = model(image, conf=confidence / 100)[0]

    # Draw on image
    img = image.copy()
    draw = ImageDraw.Draw(img)

    counts = {"With Helmet": 0, "Without Helmet": 0}
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_name = model.names[int(box.cls[0])]
        conf_val = float(box.conf[0])
        color = COLORS.get(cls_name, "#FFFF00")

        counts[cls_name] = counts.get(cls_name, 0) + 1
        detections.append(f"• {cls_name}: {conf_val:.1%}")

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Label background
        label = f"{cls_name} {conf_val:.0%}"
        bbox = draw.textbbox((x1, y1 - 22), label)
        draw.rectangle([x1, y1 - 24, bbox[2] + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - 22), label, fill="black")

    total = sum(counts.values())

    if total == 0:
        summary = "⚠️ No riders detected. Try lowering the confidence threshold."
    else:
        lines = [
            f"**Total Detected: {total}**",
            f"✅ With Helmet: {counts['With Helmet']}",
            f"🚨 Without Helmet: {counts['Without Helmet']}",
            "",
        ] + detections
        summary = "\n".join(lines)

    return img, summary


# ─── UI ────────────────────────────────────────────────────────────────────────
css = """
* { font-family: 'Courier New', monospace; }

body { background: #0a0a0a; }

.gradio-container {
    background: #0d0d0d !important;
    max-width: 1100px !important;
}

#title {
    text-align: center;
    padding: 24px 0 8px;
    color: #00FF88;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

#subtitle {
    text-align: center;
    color: #555;
    font-size: 0.85rem;
    letter-spacing: 3px;
    margin-bottom: 24px;
}

.upload-zone {
    border: 2px dashed #00FF88 !important;
    background: #111 !important;
    border-radius: 12px !important;
}

button.primary {
    background: #00FF88 !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 1px !important;
    border-radius: 8px !important;
    padding: 12px 32px !important;
    border: none !important;
    cursor: pointer !important;
}

button.primary:hover {
    background: #00cc6e !important;
}

.result-box {
    background: #111 !important;
    border: 1px solid #222 !important;
    border-radius: 12px !important;
    color: #eee !important;
    font-size: 1rem !important;
    padding: 16px !important;
    line-height: 1.8 !important;
}

label { color: #888 !important; font-size: 0.75rem !important; letter-spacing: 2px !important; }

.footer { text-align: center; color: #333; font-size: 0.75rem; margin-top: 24px; letter-spacing: 2px; }
"""

with gr.Blocks(css=css, title="Helmet Detection") as demo:

    gr.HTML('<div id="title">⛑ HELMET DETECTION SYSTEM</div>')
    gr.HTML('<div id="subtitle">SAINTGITS COLLEGE IEEE · YOLO11s · AI-POWERED</div>')

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="DROP IMAGE HERE",
                elem_classes=["upload-zone"],
                height=380,
            )
            confidence = gr.Slider(
                minimum=10, maximum=95, value=50, step=5,
                label="CONFIDENCE THRESHOLD (%)",
            )
            detect_btn = gr.Button("⚡ DETECT", variant="primary")

        with gr.Column(scale=1):
            output_image = gr.Image(
                type="pil",
                label="DETECTION RESULT",
                height=380,
            )
            output_text = gr.Markdown(
                value="*Results will appear here after detection.*",
                elem_classes=["result-box"],
            )

    detect_btn.click(
        fn=detect,
        inputs=[input_image, confidence],
        outputs=[output_image, output_text],
    )

    # Also run on image upload
    input_image.change(
        fn=detect,
        inputs=[input_image, confidence],
        outputs=[output_image, output_text],
    )

    gr.HTML('<div class="footer">DRAG · DROP · DETECT</div>')


# ─── LAUNCH ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        share=False,       # set True to get a public URL
        inbrowser=True,    # auto opens browser
        show_error=True,
    )