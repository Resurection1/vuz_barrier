from io import BytesIO
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def safe_text(value):
    value = ILLEGAL_CHARACTERS_RE.sub("", str(value))
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def excel_report(records):
    wb = Workbook()
    summary = wb.active
    summary.title = "История"
    summary.append(["ID", "Дата UTC", "Файл", "Тип", "Статус", "Обнаружен", "Число объектов / максимум в кадре",
                    "Порог уверенности", "Наибольшая уверенность", "Время обработки мс",
                    "Кадров обработано", "Кадров со шлагбаумом", "Ошибка"])
    boxes = wb.create_sheet("Обнаружения")
    boxes.append(["ID запроса", "Файл", "Кадр с нуля", "Время в видео с", "Класс", "Уверенность", "x1", "y1", "x2", "y2"])
    for r in records:
        summary.append([r["id"], r["created_at"], safe_text(r["filename"]), r["kind"], r["status"],
                        "Да" if r.get("found") else ("Нет" if r["status"] == "done" else ""),
                        r.get("count"), r["confidence_threshold"], r.get("best_confidence"), r.get("processing_ms"),
                        r.get("frames_processed"), r.get("frames_with_barrier"), safe_text(r.get("error", ""))])
        frames = r.get("frames", [{"frame": 0, "time_seconds": 0, "detections": r.get("detections", [])}])
        for frame in frames:
            for det in frame["detections"]:
                boxes.append([r["id"], safe_text(r["filename"]), frame["frame"], frame["time_seconds"],
                              det["class_name"], det["confidence"], *det["bbox"]])
    note = wb.create_sheet("Пояснения")
    note.append(["Показатель", "Значение"])
    note.append(["Фото", "Число объектов — количество рамок шлагбаумов на изображении."])
    note.append(["Видео", "Число объектов — максимум рамок в одном кадре, не число уникальных шлагбаумов."])
    note.append(["Уверенность", "Оценка модели для конкретного обнаружения; это не точность системы на датасете."])
    note.append(["Координаты", "Пиксели результирующего изображения/кадра; начало координат — левый верхний угол."])
    for ws in wb:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="193B50")
            c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 40
        for column in ws.columns:
            ws.column_dimensions[column[0].column_letter].width = min(50, max(14, max(len(str(c.value or "")) for c in column) + 2))
    note.column_dimensions["B"].width = 100
    content = BytesIO()
    wb.save(content)
    return content.getvalue()
