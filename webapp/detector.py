from contextlib import contextmanager
from io import BytesIO
import math
import threading
import time
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


PIL_OPEN = Image.open

class InvalidMedia(ValueError):
    pass

class BusyError(RuntimeError):
    pass

class Detector:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        if not self.settings.model_path.is_file():
            raise FileNotFoundError("Не найден best.pt. Проверьте путь BARRIER_MODEL_PATH.")
        from ultralytics import YOLO
        self.model = YOLO(str(self.settings.model_path))
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        self.class_ids = [k for k, v in names.items() if v in {"shlagbaum", "barrier", "шлагбаум"}]
        if not self.class_ids:
            raise ValueError("В модели нет класса шлагбаума. Нужны обученные веса best.pt.")
        self.predict(np.zeros((640, 640, 3), dtype=np.uint8), 0.5)

    @contextmanager
    def session(self):
        if not self.lock.acquire(blocking=False):
            raise BusyError("Сервер обрабатывает другой файл. Повторите запрос после завершения.")
        try:
            yield
        finally:
            self.lock.release()

    def predict(self, frame, confidence):
        result = self.model.predict(frame, conf=confidence, imgsz=640,
                                    classes=self.class_ids, device=self.settings.device, verbose=False)[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                detections.append({"class_id": int(box.cls.item()), "class_name": "shlagbaum",
                                   "confidence": round(float(box.conf.item()), 6),
                                   "bbox": [round(float(x), 2) for x in box.xyxy[0].tolist()]})
        return result.plot(), detections

    def image(self, source, destination, confidence):
        raw = source.read_bytes()
        try:
            with PIL_OPEN(BytesIO(raw)) as im:
                if im.width * im.height > self.settings.max_image_pixels:
                    raise InvalidMedia("Изображение превышает 20 мегапикселей.")
                im.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InvalidMedia("Файл не является корректным изображением.") from exc
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidMedia("OpenCV не удалось прочитать изображение.")
        annotated, detections = self.predict(frame, confidence)
        ok, encoded = cv2.imencode(".jpg", annotated)
        if not ok:
            raise RuntimeError("Не удалось сохранить результат.")
        destination.write_bytes(encoded.tobytes())
        return {"count": len(detections), "count_meaning": "objects_in_image",
                "found": bool(detections), "best_confidence": max((x["confidence"] for x in detections), default=0),
                "width": frame.shape[1], "height": frame.shape[0], "detections": detections,
                "frames_processed": 1, "frames_with_barrier": int(bool(detections))}

    def video(self, source, destination, preview, confidence):
        import imageio_ffmpeg
        cap = cv2.VideoCapture(str(source))
        writer = None
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or not 1 <= fps <= 120:
                raise InvalidMedia("Не удалось прочитать видео или определить частоту кадров.")
            declared_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if declared_frames > self.settings.max_video_frames or declared_frames / fps > self.settings.max_video_seconds + 0.05:
                raise InvalidMedia("Видео должно быть не длиннее 30 секунд и 900 кадров.")
            frames = []
            best_confidence = 0
            max_count = 0
            best_preview_score = (-1, -1)
            started = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index = len(frames)
                if index >= self.settings.max_video_frames or (index + 1) / fps > self.settings.max_video_seconds + 0.05:
                    raise InvalidMedia("Видео превышает ограничение длительности; результат не сохранён.")
                if time.perf_counter() - started > 300:
                    raise InvalidMedia("Обработка превысила 5 минут. Используйте более короткое видео.")
                h, w = frame.shape[:2]
                scale = min(1, 1280 / w, 720 / h)
                size = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
                frame = cv2.resize(frame, size)
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(str(destination), size, fps=fps, codec="libx264",
                        pix_fmt_in="bgr24", pix_fmt_out="yuv420p", macro_block_size=2, ffmpeg_log_level="error",
                        output_params=["-movflags", "+faststart", "-preset", "veryfast", "-crf", "23"])
                    writer.send(None)
                annotated, detections = self.predict(frame, confidence)
                writer.send(np.ascontiguousarray(annotated))
                score = max((x["confidence"] for x in detections), default=0)
                if (len(detections), score) > best_preview_score:
                    encoded_ok, encoded = cv2.imencode(".jpg", annotated)
                    if not encoded_ok:
                        raise RuntimeError("Не удалось сохранить кадр предпросмотра.")
                    preview.write_bytes(encoded.tobytes())
                    best_preview_score = (len(detections), score)
                frames.append({"frame": index, "time_seconds": round(index / fps, 3),
                               "count": len(detections), "detections": detections})
                best_confidence = max(best_confidence, score)
                max_count = max(max_count, len(detections))
            if not frames:
                raise InvalidMedia("Видеофайл не содержит читаемых кадров.")
            if declared_frames > 0 and len(frames) < int(declared_frames) - 1:
                raise InvalidMedia("Видео прочитано не полностью. Проверьте файл и кодек.")
            writer.close()
            writer = None
            if not destination.is_file() or destination.stat().st_size == 0:
                raise RuntimeError("Не удалось записать обработанное видео.")
            return {"count": max_count, "count_meaning": "max_objects_in_one_frame", "found": max_count > 0,
                    "best_confidence": best_confidence, "frames_processed": len(frames),
                    "frames_with_barrier": sum(f["count"] > 0 for f in frames),
                    "duration_seconds": round(len(frames) / fps, 3), "fps": fps,
                    "width": size[0], "height": size[1], "frames": frames, "audio_preserved": False}
        finally:
            cap.release()
            if writer is not None:
                writer.close()
