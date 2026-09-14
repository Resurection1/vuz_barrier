from pathlib import Path
from tempfile import TemporaryDirectory
import json
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'runs/evaluation'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        config = Path(temp) / 'data.yaml'
        config.write_text(yaml.safe_dump({'path': str(ROOT / 'dataset'), 'train': 'images/train',
                                         'val': 'images/val', 'names': {0: 'shlagbaum'}}), encoding='utf-8')
        model = YOLO(str(ROOT / 'runs/detect/shlagbaum_detector/weights/best.pt'))
        result = model.val(data=str(config), split='val', imgsz=640, batch=1,
                           device='cpu', workers=0, plots=False, project=str(output), name='validation')
        value = {'split': 'val', 'independent_test': False, 'images': 15,
                 'metrics': {k: float(v) for k, v in result.results_dict.items()},
                 'speed_ms': {k: float(v) for k, v in result.speed.items()}}
        (output / 'metrics.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(value, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
