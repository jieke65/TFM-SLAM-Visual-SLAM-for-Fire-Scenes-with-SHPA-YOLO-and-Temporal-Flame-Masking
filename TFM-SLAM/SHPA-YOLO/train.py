from ultralytics import YOLO


if __name__ == "__main__":
    model = YOLO("ablation_simam_attention_head.yaml")
    model.load("model/yolov8n-seg.pt")

    results = model.train(
        data="ultralytics/cfg/datasets/fire-1.yaml",
        epochs=300,
        patience=50,
        imgsz=640,
        batch=16,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=20,
        seed=0,
        deterministic=True,
        amp=True,
        plots=True,
        workers=0,
        device=0,
        name="simam_bifpn_attention_head",
    )
