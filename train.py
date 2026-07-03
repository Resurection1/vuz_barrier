from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = str(Path(__file__).resolve().parent / "runs" / "detect")


def main():
    print(f"Результаты обучения будут сохранены в: {PROJECT_DIR}")
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=150,
        imgsz=640,
        batch=8,
        patience=40,
        name="shlagbaum_detector",
        project=PROJECT_DIR,
        exist_ok=True,
        seed=42,
        freeze=10,
        lr0=0.001,
        mosaic=0.3,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
    )

    best_path = model.trainer.best
    print("\nОбучение завершено.")
    print(f"Лучшие веса модели сохранены в: {best_path}")
    print("Именно этот путь нужно будет указать в приложении app.py")


if __name__ == "__main__":
    main()