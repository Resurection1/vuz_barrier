import os
import threading
from datetime import datetime
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_MODEL_PATH = os.path.join(
    "runs", "detect", "shlagbaum_detector", "weights", "best.pt"
)


class BarrierDetectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Определение шлагбаума на парковке")
        self.root.geometry("880x640")
        self.root.minsize(780, 560)

        self.model = None
        self.model_path = tk.StringVar(value=DEFAULT_MODEL_PATH)
        self.confidence = tk.DoubleVar(value=0.5)

        self.single_image_path = tk.StringVar()
        self.input_folder_path = tk.StringVar()
        self.output_folder_path = tk.StringVar(
            value=os.path.join(os.getcwd(), "results"))

        self._build_ui()

    def _build_ui(self):
        top_frame = ttk.LabelFrame(self.root, text="Модель")
        top_frame.pack(fill="x", padx=10, pady=8)

        ttk.Entry(top_frame, textvariable=self.model_path).pack(
            side="left", fill="x", expand=True, padx=(8, 4), pady=8
        )
        ttk.Button(top_frame, text="Обзор...", command=self._choose_model).pack(
            side="left", padx=4, pady=8
        )
        ttk.Button(top_frame, text="Загрузить модель", command=self._load_model).pack(
            side="left", padx=(4, 8), pady=8
        )

        conf_frame = ttk.Frame(top_frame)
        conf_frame.pack(side="left", padx=8)
        ttk.Label(conf_frame, text="Порог уверенности:").pack(side="left")
        ttk.Spinbox(
            conf_frame, from_=0.1, to=0.95, increment=0.05, width=5,
            textvariable=self.confidence
        ).pack(side="left", padx=4)

        self.model_status_label = ttk.Label(
            self.root, text="Модель не загружена", foreground="red")
        self.model_status_label.pack(anchor="w", padx=14)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=8)

        self.tab_single = ttk.Frame(notebook)
        self.tab_batch = ttk.Frame(notebook)
        notebook.add(self.tab_single, text="Одна фотография")
        notebook.add(self.tab_batch, text="Папка с фотографиями")

        self._build_single_tab()
        self._build_batch_tab()

    def _build_single_tab(self):
        frame = self.tab_single

        row = ttk.Frame(frame)
        row.pack(fill="x", padx=8, pady=8)
        ttk.Entry(row, textvariable=self.single_image_path).pack(
            side="left", fill="x", expand=True, padx=(0, 4)
        )
        ttk.Button(row, text="Выбрать фото...",
                   command=self._choose_single_image).pack(side="left", padx=4)
        ttk.Button(row, text="Проверить", command=self._run_single).pack(
            side="left", padx=4)

        self.single_result_label = ttk.Label(
            frame, text="", font=("Segoe UI", 12, "bold"))
        self.single_result_label.pack(pady=6)

        self.single_image_canvas = tk.Label(frame, background="#dddddd")
        self.single_image_canvas.pack(fill="both", expand=True, padx=8, pady=8)

    def _build_batch_tab(self):
        frame = self.tab_batch

        row1 = ttk.Frame(frame)
        row1.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Label(row1, text="Папка с фото:").pack(side="left")
        ttk.Entry(row1, textvariable=self.input_folder_path).pack(
            side="left", fill="x", expand=True, padx=6
        )
        ttk.Button(row1, text="Обзор...",
                   command=self._choose_input_folder).pack(side="left")

        row2 = ttk.Frame(frame)
        row2.pack(fill="x", padx=8, pady=4)
        ttk.Label(row2, text="Папка результата:").pack(side="left")
        ttk.Entry(row2, textvariable=self.output_folder_path).pack(
            side="left", fill="x", expand=True, padx=6
        )
        ttk.Button(row2, text="Обзор...",
                   command=self._choose_output_folder).pack(side="left")

        row3 = ttk.Frame(frame)
        row3.pack(fill="x", padx=8, pady=6)
        self.run_batch_button = ttk.Button(
            row3, text="Запустить анализ папки", command=self._run_batch_thread)
        self.run_batch_button.pack(side="left")
        self.progress = ttk.Progressbar(row3, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=8)

        self.log_text = tk.Text(
            frame, height=18, state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=8, pady=8)

    def _choose_model(self):
        path = filedialog.askopenfilename(
            title="Выберите файл модели (.pt)",
            filetypes=[("PyTorch weights", "*.pt"), ("Все файлы", "*.*")],
        )
        if path:
            self.model_path.set(path)

    def _load_model(self):
        if YOLO is None:
            messagebox.showerror(
                "Ошибка",
                "Не установлена библиотека ultralytics.\nВыполните: pip install -r requirements.txt",
            )
            return
        path = self.model_path.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Ошибка", f"Файл модели не найден:\n{path}\n\n"
                                 "Сначала обучите модель командой:\n    python train.py")
            return
        try:
            self.model = YOLO(path)
            self.model_status_label.config(
                text=f"Модель загружена: {os.path.basename(path)}", foreground="green")
        except Exception as e:
            messagebox.showerror("Ошибка загрузки модели", str(e))

    def _ensure_model_loaded(self) -> bool:
        if self.model is None:
            self._load_model()
        return self.model is not None

    def _choose_single_image(self):
        path = filedialog.askopenfilename(
            title="Выберите фотографию",
            filetypes=[("Изображения", " ".join(
                f"*{ext}" for ext in IMAGE_EXTENSIONS))],
        )
        if path:
            self.single_image_path.set(path)

    def _choose_input_folder(self):
        path = filedialog.askdirectory(title="Выберите папку с фотографиями")
        if path:
            self.input_folder_path.set(path)

    def _choose_output_folder(self):
        path = filedialog.askdirectory(title="Выберите папку результата")
        if path:
            self.output_folder_path.set(path)

    def _log(self, text: str):
        self.log_text.config(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _detect_and_draw(self, image_path: str):
        """
        Запускает модель на изображении.
        Возвращает (найден: bool, аннотированное_изображение (BGR, numpy),
        лучшая_уверенность: float)
        """
        conf_threshold = float(self.confidence.get())
        results = self.model.predict(
            source=image_path, conf=conf_threshold, verbose=False)

        image = cv2.imread(image_path)
        found = False
        best_conf = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                if conf < conf_threshold:
                    continue
                found = True
                best_conf = max(best_conf, conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"shlagbaum {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(
                    image, (x1, y1 - th - 8),
                    (x1 + tw + 4, y1), (0, 0, 255), -1
                )
                cv2.putText(image, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return found, image, best_conf

    def _run_single(self):
        if not self._ensure_model_loaded():
            return
        path = self.single_image_path.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Ошибка", "Сначала выберите файл фотографии")
            return

        try:
            found, annotated, conf = self._detect_and_draw(path)
        except Exception as e:
            messagebox.showerror("Ошибка обработки", str(e))
            return

        if found:
            self.single_result_label.config(
                text=f"Шлагбаум ОБНАРУЖЕН (уверенность {conf:.0%})",
                foreground="red"
            )
        else:
            self.single_result_label.config(
                text="Шлагбаум НЕ обнаружен", foreground="green")

        self._show_image_on_canvas(annotated)

        out_dir = self.output_folder_path.get().strip(
        ) or os.path.join(os.getcwd(), "results")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "single_" + os.path.basename(path))
        cv2.imwrite(out_path, annotated)

    def _show_image_on_canvas(self, bgr_image, max_size=(760, 420)):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail(max_size)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.single_image_canvas.configure(image=tk_img)
        self.single_image_canvas.image = tk_img

    def _run_batch_thread(self):
        thread = threading.Thread(target=self._run_batch, daemon=True)
        thread.start()

    def _run_batch(self):
        if not self._ensure_model_loaded():
            return

        input_dir = self.input_folder_path.get().strip()
        output_dir = self.output_folder_path.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror(
                "Ошибка", "Укажите корректную папку с фотографиями")
            return
        if not output_dir:
            messagebox.showerror("Ошибка", "Укажите папку результата")
            return
        os.makedirs(output_dir, exist_ok=True)

        images = [
            f for f in sorted(os.listdir(input_dir))
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]
        if not images:
            messagebox.showinfo(
                "Информация", "В указанной папке не найдено изображений")
            return

        self.run_batch_button.config(state="disabled")
        self.progress.config(maximum=len(images), value=0)
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

        log_lines = [
            f"Анализ запущен: {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"Всего фото: {len(images)}", "-" * 50
            ]

        found_count = 0
        for i, filename in enumerate(images, start=1):
            path = os.path.join(input_dir, filename)
            try:
                found, annotated, conf = self._detect_and_draw(path)
            except Exception as e:
                line = f"[ОШИБКА] {filename}: {e}"
                log_lines.append(line)
                self._log(line)
                self.progress.config(value=i)
                continue

            status = f"ЕСТЬ шлагбаум ({conf:.0%})" if found else "нет шлагбаума"
            if found:
                found_count += 1

            out_path = os.path.join(output_dir, filename)
            cv2.imwrite(out_path, annotated)

            line = f"{filename}: {status}"
            log_lines.append(line)
            self._log(line)
            self.progress.config(value=i)

        summary = f"-" * 50 + \
            f"\nГотово. Шлагбаум найден на {found_count} из {len(images)} фото."
        log_lines.append(summary)
        self._log(summary)

        report_path = os.path.join(output_dir, "report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines))

        self.run_batch_button.config(state="normal")
        messagebox.showinfo("Готово", f"Обработка завершена.\nШлагбаум найден на {found_count} из {len(images)} фото.\n\n"
                            f"Результаты и отчёт (report.txt) сохранены в:\n{output_dir}")


def main():
    root = tk.Tk()
    app = BarrierDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
