from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4
import logging
import time

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .database import History
from .detector import Detector, InvalidMedia, BusyError
from .reports import excel_report

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}


def create_app(settings=None, detector=None):
    settings = settings or Settings()
    history = History(settings.database)
    detector = detector or Detector(settings)

    @asynccontextmanager
    async def lifespan(app):
        for path in (settings.data_dir, settings.results_dir, settings.uploads_dir):
            path.mkdir(parents=True, exist_ok=True)
        history.initialize()
        app.state.model_error = None
        try:
            await run_in_threadpool(detector.load)
        except Exception:
            logger.exception("Model initialization failed")
            app.state.model_error = "Не удалось загрузить модель. Проверьте best.pt и зависимости; подробности в терминале сервера."
        yield

    app = FastAPI(title="Анализ наличия шлагбаума на парковке", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.history = history
    app.state.detector = detector
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        error = app.state.model_error
        return JSONResponse({"status": "error" if error else "ready", "model": settings.model_path.name,
            "detail": error, "max_upload_mb": settings.max_upload_bytes // 1024 // 1024,
            "max_video_seconds": settings.max_video_seconds}, status_code=503 if error else 200)

    @app.post("/api/process", status_code=201)
    def process(file: Annotated[UploadFile, File()],
                confidence: Annotated[float, Form(ge=0.05, le=0.95)] = 0.5):
        request_id = uuid4().hex

        filename = Path((file.filename or "file").replace("\\", "/")).name[:200]
        suffix = Path(filename).suffix.lower()
        kind = "image" if suffix in IMAGES else "video" if suffix in VIDEOS else "unknown"
        item = {"id": request_id, "filename": filename, "kind": kind,
                "created_at": datetime.now(timezone.utc).isoformat(), "status": "processing",
                "confidence_threshold": confidence, "model": settings.model_path.name}
        source = settings.uploads_dir / f"{request_id}{suffix if kind != 'unknown' else '.bin'}"
        output = settings.results_dir / f"{request_id}{'.mp4' if kind == 'video' else '.jpg'}"
        preview = settings.results_dir / f"{request_id}_preview.jpg"
        history.save(item)
        started = time.perf_counter()
        try:
            if kind == "unknown":
                raise HTTPException(415, "Поддерживаются JPG, PNG, BMP, WEBP и видео MP4, AVI, MOV, MKV.")
            if app.state.model_error:
                raise HTTPException(503, app.state.model_error)
            with detector.session():
                total = 0
                with source.open("wb") as handle:
                    while chunk := file.file.read(1024 * 1024):
                        total += len(chunk)
                        if total > settings.max_upload_bytes:
                            raise HTTPException(413, "Максимальный размер файла — 50 МБ.")
                        handle.write(chunk)
                if total == 0:
                    raise HTTPException(400, "Загружен пустой файл.")
                if kind == "image":
                    result = detector.image(source, output, confidence)
                else:
                    result = detector.video(source, output, preview, confidence)
            item.update(result, status="done", processing_ms=round((time.perf_counter() - started) * 1000, 2),
                        result_url=f"/api/results/{request_id}/media",
                        preview_url=f"/api/results/{request_id}/preview",
                        export_url=f"/api/history/{request_id}/export.xlsx")
            history.save(item)
            return item
        except Exception as exc:
            if isinstance(exc, HTTPException):
                code, detail = exc.status_code, str(exc.detail)
            elif isinstance(exc, InvalidMedia):
                code, detail = 400, str(exc)
            elif isinstance(exc, BusyError):
                code, detail = 409, str(exc)
            else:
                logger.exception("Processing failed for %s", request_id)
                code, detail = 500, "Ошибка обработки. Подробности в терминале сервера."

            for key in ("result_url", "preview_url", "export_url"):
                item.pop(key, None)
            item.update(status="error", error=detail, processing_ms=round((time.perf_counter() - started) * 1000, 2))
            history.save(item)
            output.unlink(missing_ok=True)
            preview.unlink(missing_ok=True)
            return JSONResponse({"detail": detail, "request_id": request_id}, status_code=code)
        finally:
            file.file.close()
            source.unlink(missing_ok=True)

    @app.get("/api/history")
    def list_history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
        result = history.list(limit, offset)

        result["items"] = [{k: v for k, v in x.items() if k not in {"frames", "detections"}} for x in result["items"]]
        return result

    def get_item(request_id):
        item = history.get(request_id)
        if item is None:
            raise HTTPException(404, "Запрос не найден.")
        return item

    def download_excel(records, name):
        return Response(excel_report(records), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'})

    @app.get("/api/history/export.xlsx")
    def export_all():
        return download_excel(history.all(), "barrier_history")

    @app.get("/api/history/{request_id}")
    def history_detail(request_id: UUID):
        return get_item(request_id.hex)

    @app.get("/api/history/{request_id}/export.xlsx")
    def export_one(request_id: UUID):
        return download_excel([get_item(request_id.hex)], f"barrier_{request_id.hex}")

    @app.get("/api/results/{request_id}/{variant}")
    def media(request_id: UUID, variant: str, download: bool = False):
        item = get_item(request_id.hex)
        if item["status"] != "done" or variant not in {"media", "preview"}:
            raise HTTPException(404, "Результат недоступен.")
        if variant == "preview" and item["kind"] == "video":
            path = settings.results_dir / f"{request_id.hex}_preview.jpg"
        else:
            path = settings.results_dir / f"{request_id.hex}{'.mp4' if item['kind'] == 'video' else '.jpg'}"
        if not path.is_file():
            raise HTTPException(404, "Файл результата отсутствует.")
        return FileResponse(path, media_type="video/mp4" if path.suffix == ".mp4" else "image/jpeg",
                            filename=path.name if download else None)

    return app
