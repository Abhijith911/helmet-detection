from ultralytics import YOLO
import torch

if __name__ == '__main__':
    # Check GPU
    print(f"CUDA Available : {torch.cuda.is_available()}")
    print(f"GPU            : {torch.cuda.get_device_name(0)}")

    # Load model
    model = YOLO("yolo11s.pt")

    # Train
    model.train(
        data     = "data.yaml",
        epochs   = 50,
        imgsz    = 640,
        batch    = 16,
        device   = 0,
        half     = True,
        optimizer= "AdamW",
        lr0      = 0.001,
        patience = 20,
        plots    = True,
        project  = "helmet_detection",
        name     = "round1_continued",
        workers  = 4,        # reduced for Windows stability
    )

    print("✅ Training complete!")
    print("Best weights: helmet_detection/round1/weights/best.pt")