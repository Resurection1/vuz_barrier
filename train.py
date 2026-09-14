import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        config = Path(temp) / 'data.yaml'
        config.write_text(yaml.safe_dump({'path': str(ROOT / 'dataset'), 'train': 'images/train',
                                         'val': 'images/val', 'names': {0: 'shlagbaum'}}), encoding='utf-8')
        model = YOLO(str(ROOT / 'yolov8n.pt'))
        model.train(data=str(config), epochs=args.epochs, imgsz=640, batch=8, patience=40,
                    name='retrain', project=str(ROOT / 'runs/detect'), exist_ok=False,
                    seed=42, freeze=10, lr0=0.001, mosaic=0.3, degrees=5.0,
                    translate=0.1, scale=0.3, device=args.device, workers=0)
        print('Новые веса:', model.trainer.best)
        print('Для веб-приложения укажите этот файл через BARRIER_MODEL_PATH.')

if __name__ == '__main__':
    main()
