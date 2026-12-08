import tkinter as tk
from tkinter import ttk

from .pipeline import ALGORITHMS


FONT = ("Segoe UI", 11)
MODALITY_NAMES = {"all": "Все доступные", "rgb": "RGB", "ir": "ИК"}
ALGORITHM_TITLES = {item.name: item.title for item in ALGORITHMS.values()} | {
    "ColorReduction": "Оттенки серого / бинаризация",
    "Mosaic": "Мозаика 2 × 2",
}

ALGORITHM_HELP = {
    "GaussianNoise": "Добавляет независимый шум с нулевым средним. Чем выше σ, тем заметнее зерно.",
    "RayleighNoise": "Добавляет к ИК-кадру положительный шум с распределением Рэлея.",
    "ExponentialNoise": "Добавляет к ИК-кадру положительный экспоненциальный шум.",
    "MeanFilter": "Заменяет каждый пиксель средним по окрестности. Большое окно даёт более сильное размытие.",
    "GaussianFilter": "Сглаживает изображение, отдавая больший вес пикселям ближе к центру окна.",
    "MedianFilter": "Заменяет пиксель медианой по окну 3 × 3. Подавляет одиночные яркие и тёмные точки.",
    "HistogramEqualization": "Перераспределяет яркость для повышения контраста. В RGB меняет яркость Y.",
    "StatisticalColorTransfer": "Переносит статистику цвета с эталонов той же подтверждённой высоты. При отсутствии эталонов шаг пропускается.",
    "YIQAugmentation": "Отдельно изменяет яркость Y и компоненты цветности I и Q.",
    "ColorReduction": "Преобразует RGB в оттенки серого или два уровня яркости.",
    "ColorRestoration": "Восстанавливает цветность по RGB-эталонам обучающего раздела и сглаживает её.",
    "GradientSharpen": "Выделяет контуры оператором Собеля или Превитта и усиливает резкость.",
    "AlphaPatchMix": "Смешивает участки двух пар одного раздела с плавной границей. Области с неоднозначной разметкой пропускаются.",
    "Rotate": "Поворачивает оба изображения и их рамки вокруг центра. При 90° и 270° ширина и высота меняются местами.",
    "Scale": "Увеличивает или уменьшает оба изображения вокруг центра. Размер выходного кадра сохраняется.",
    "Translate": "Сдвигает оба изображения и рамки. Сдвиг задаётся долей ширины или высоты кадра.",
    "FlipHorizontal": "Зеркально отражает оба изображения и рамки слева направо.",
    "FlipVertical": "Зеркально отражает оба изображения и рамки сверху вниз.",
    "Shear": "Наклоняет геометрию кадра и рамок по горизонтали или вертикали.",
    "CropResize": "Кадрирует оба изображения и растягивает вырезанную область до исходных размеров.",
    "DensityLimit": "Проверяет число объектов относительно максимума в обучающем разделе.",
    "Mosaic": "Собирает четыре пары одного раздела в один общий кадр и пересчитывает разметку.",
}

PARAMETER_LABELS = {
    "sigma_rgb": ("Шум RGB, σ", "В уровнях яркости для 8-битного RGB. Пример: 8."),
    "sigma_ir": ("Шум ИК, %", "В процентах от диапазона интенсивности ИК. Пример: 2 означает 2%."),
    "scale": ("Масштаб шума", "При увеличении параметра шум сильнее осветляет ИК-кадр."),
    "size": ("Размер окна", "Число пикселей по каждой стороне окна."),
    "sigma": ("Сглаживание, σ", "Большее значение сильнее размывает мелкие детали."),
    "blend": ("Доля эталонного цвета", "0 оставляет исходные цвета, 1 полностью применяет коррекцию."),
    "y_shift": ("Сдвиг яркости Y", "Доля диапазона яркости. Пример: 0,04 осветляет, −0,04 затемняет."),
    "y_scale": ("Множитель яркости Y", "1 сохраняет яркость. Значения больше 1 усиливают её."),
    "i_scale": ("Множитель цветности I", "1 сохраняет исходную компоненту I."),
    "q_scale": ("Множитель цветности Q", "1 сохраняет исходную компоненту Q."),
    "mode": ("Режим", "Вариант работы выбранного алгоритма."),
    "smoothing": ("Сглаживание цветности, σ", "Большее значение смягчает цветовые переходы."),
    "k": ("Сила усиления, k", "Увеличьте значение, чтобы сильнее подчеркнуть контуры."),
    "width": ("Ширина, px", "Горизонтальный размер в пикселях."),
    "height": ("Высота, px", "Вертикальный размер в пикселях."),
    "border": ("Ширина перехода, px", "Удвоенная ширина перехода должна быть меньше каждой стороны патча."),
    "count": ("Количество патчей", "Используется в режиме случайного размещения."),
    "angle": ("Угол поворота, °", "Положительное значение поворачивает по часовой стрелке. Примеры: 90, 180, 270."),
    "factor": ("Коэффициент масштаба", "0,8 уменьшает, 1 сохраняет размер, 1,2 увеличивает."),
    "zoom_min": ("Минимальное приближение", "Нижняя граница масштаба плитки. 1 соответствует минимальному покрытию плитки."),
    "zoom_max": ("Максимальное приближение", "Верхняя граница масштаба плитки. Должна быть не меньше минимальной."),
}

POSITION_LABELS = {
    "Translate": {
        "x": ("Сдвиг по горизонтали", "Доля ширины. Пример: 0,1 сдвигает вправо на 10%."),
        "y": ("Сдвиг по вертикали", "Доля высоты. Пример: −0,1 сдвигает вверх на 10%."),
    },
    "Shear": {
        "x": ("Горизонтальный скос, °", "Смещение столбцов в зависимости от вертикальной координаты."),
        "y": ("Вертикальный скос, °", "Смещение строк в зависимости от горизонтальной координаты."),
    },
    "CropResize": {
        "width": ("Доля ширины кадра", "Пример: 0,8 оставляет 80% исходной ширины."),
        "height": ("Доля высоты кадра", "Пример: 0,8 оставляет 80% исходной высоты."),
        "x": ("Положение по горизонтали", "0 — левый край, 0,5 — центр, 1 — правый край."),
        "y": ("Положение по вертикали", "0 — верх, 0,5 — центр, 1 — низ."),
    },
}

CHOICE_LABELS = {
    "checkerboard": "Шахматный порядок",
    "random": "Случайное размещение",
    "gray": "Оттенки серого",
    "binary": "Бинаризация",
    "sobel": "Собель",
    "prewitt": "Превитт",
    3: "3 × 3",
    5: "5 × 5",
}


def screen_bounds(widget):
    x, y = widget.winfo_vrootx(), widget.winfo_vrooty()
    return x, y, x + widget.winfo_vrootwidth(), y + widget.winfo_vrootheight()


class Tooltip:
    def __init__(self, widget, text, tag=None):
        self.widget, self.text = widget, text
        self.window = None
        self.show_job = self.hide_job = None
        if tag is None:
            widget.bind("<Enter>", self.enter, add="+")
            widget.bind("<Leave>", self.hide, add="+")
        else:
            widget.tag_bind(tag, "<Enter>", self.enter, add="+")
            widget.tag_bind(tag, "<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def enter(self, _event):
        self.hide()
        self.show_job = self.widget.after(550, self.show)

    def show(self):
        self.show_job = None
        text = self.text() if callable(self.text) else self.text
        if not text:
            return
        self.window = tip = tk.Toplevel(self.widget)
        tip.withdraw()
        tip.overrideredirect(True)
        tip.attributes("-topmost", True)
        ttk.Label(tip, text=text, wraplength=355, justify="left", padding=(10, 7),
                  background="#fff6d8", foreground="#242a32", font=("Segoe UI", 10)).pack()
        tip.update_idletasks()
        x, y = self.widget.winfo_pointerxy()
        left, top, right, bottom = screen_bounds(self.widget)
        width, height = tip.winfo_reqwidth(), tip.winfo_reqheight()
        x = max(left, min(x + 14, right - width))
        y = y + 20 if y + 20 + height <= bottom else max(top, y - height - 8)
        tip.geometry(f"+{x}+{y}")
        tip.deiconify()
        self.hide_job = self.widget.after(60_000, self.hide)

    def hide(self, _event=None):
        for job in (self.show_job, self.hide_job):
            if job is not None:
                self.widget.after_cancel(job)
        self.show_job = self.hide_job = None
        if self.window is not None:
            if self.window.winfo_exists():
                self.window.destroy()
            self.window = None


def field(parent, row, label, variable, help_text, choices=None, *, editable=False):
    caption = ttk.Label(parent, text=label, font=FONT)
    caption.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
    if choices is None:
        control = ttk.Entry(parent, textvariable=variable, font=FONT, width=19)
    else:
        control = ttk.Combobox(parent, textvariable=variable, values=choices,
                               state="normal" if editable else "readonly", font=FONT, width=19)
    control.grid(row=row, column=1, sticky="ew", pady=5)
    Tooltip(caption, help_text)
    Tooltip(control, help_text)
    return control


def format_value(value):
    return f"{value:g}" if isinstance(value, float) else str(value)


class StepDialog(tk.Toplevel):
    def __init__(self, parent, sender, save, step=None, row_y=0):
        super().__init__(parent)
        self.withdraw()
        self.transient(parent)
        self.title("Редактировать шаг" if step else "Добавить шаг")
        self.resizable(False, False)
        self.sender, self.row_y = sender, row_y
        self.save_callback = save
        self.previous_step = step or {}
        self.algorithm = tk.StringVar(self, value=ALGORITHM_TITLES[self.previous_step.get("name", "GaussianNoise")])
        self.probability = tk.StringVar(self, value=format_value(self.previous_step.get("probability", 1)))
        self.modality = tk.StringVar(self)
        self.error = tk.StringVar(self)
        self.title_to_id = {title: key for key, title in ALGORITHM_TITLES.items()}

        panel = ttk.Frame(self, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Алгоритм", font=FONT).pack(anchor="w")
        self.chooser = ttk.Combobox(panel, textvariable=self.algorithm, state="readonly",
                                    values=tuple(self.title_to_id), width=42, font=FONT)
        self.chooser.pack(fill="x", pady=(5, 9))
        Tooltip(self.chooser, "Выберите преобразование. Для выбранного алгоритма появятся доступные параметры.")
        self.chooser.bind("<<ComboboxSelected>>", self.on_algorithm_selected)
        self.description = ttk.Label(panel, wraplength=385, justify="left")
        self.description.pack(fill="x", pady=(0, 6))
        self.parameters_frame = ttk.Frame(panel)
        self.parameters_frame.pack(fill="x")
        self.parameters_frame.columnconfigure(1, weight=1)
        options = ttk.Frame(panel)
        options.pack(fill="x", pady=(2, 0))
        options.columnconfigure(1, weight=1)
        field(options, 0, "Вероятность", self.probability,
              "От 0 до 1. По умолчанию 1 — применять всегда. Пример: 0,5 — применять примерно в половине случаев.")
        ttk.Label(panel, textvariable=self.error, foreground="#9d221c", wraplength=385).pack(fill="x")
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(10, 0))
        cancel = ttk.Button(buttons, text="Отмена", command=self.destroy)
        cancel.pack(side="right", padx=(8, 0))
        Tooltip(cancel, "Закрыть форму без сохранения изменений. Клавиша Esc.")
        accept = ttk.Button(buttons, text="Сохранить" if step else "Добавить", command=self.accept)
        accept.pack(side="right")
        Tooltip(accept, "Сохранить шаг и автоматически применить текущий пресет к выбранной паре.")
        self.bind("<Escape>", lambda _: self.destroy())
        self.change_algorithm(first=True)
        self.place_near_sender()
        self.bind("<Map>", self.activate)
        self.deiconify()

    def place_near_sender(self):
        sender = self.sender
        self.update_idletasks()
        sender.update_idletasks()
        width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        left, top, right, bottom = screen_bounds(sender)
        sender_x = sender.winfo_rootx()
        x = sender_x + sender.winfo_width() + 8
        if x + width > right and sender_x - width - 8 >= left:
            x = sender_x - width - 8
        x = max(left, min(x, right - width))
        y = max(top, min(sender.winfo_rooty() + self.row_y, bottom - height - 32))
        self.geometry(f"+{x}+{y}")

    def on_algorithm_selected(self, _event):
        self.change_algorithm()
        self.place_near_sender()

    def activate(self, event):
        if event.widget is self:
            self.grab_set()
            self.chooser.focus_set()

    def change_algorithm(self, first=False):
        previous_modality = self.modality.get()
        for child in self.parameters_frame.winfo_children():
            child.destroy()
        name = self.title_to_id[self.algorithm.get()]
        algorithm = ALGORITHMS[name]
        self.description.configure(text=ALGORITHM_HELP[name])
        self.error.set("")
        self.parameters = {}
        previous = self.previous_step if first else {}
        for row, (key, spec) in enumerate(algorithm.parameters.items()):
            label, description = POSITION_LABELS.get(name, {}).get(key, PARAMETER_LABELS.get(key, (key, "")))
            value = previous.get("parameters", {}).get(key, spec.default)
            choices = {CHOICE_LABELS.get(value, format_value(value)): value for value in (spec.choices or ())}
            default = CHOICE_LABELS.get(spec.default, format_value(spec.default))
            if choices:
                rules = "Допустимые значения: " + ", ".join(choices) + "."
            else:
                low, high = map(format_value, spec.bounds)
                rules = f"Минимум {low}, максимум {high}." + (" Введите целое число." if spec.integer else "")
            display = CHOICE_LABELS.get(value, format_value(value)) if choices else format_value(value)
            variable = tk.StringVar(self, value=display)
            help_text = f"{description}\n{rules} По умолчанию {default}."
            field(self.parameters_frame, row, label, variable, help_text, tuple(choices) or None)
            self.parameters[key] = label, variable, choices
        self.modality_values = {}
        if algorithm.kind == "photo":
            modes = ("all", *algorithm.modalities) if len(algorithm.modalities) > 1 else algorithm.modalities
            self.modality_values = {MODALITY_NAMES[mode]: mode for mode in modes}
            value = MODALITY_NAMES[previous.get("modality", "all")] if first else previous_modality
            self.modality.set(value if value in self.modality_values else next(iter(self.modality_values)))
            field(self.parameters_frame, len(self.parameters), "Модальность", self.modality,
                  "Выберите, к какой части пары применить преобразование.", tuple(self.modality_values))

    def accept(self):
        algorithm = ALGORITHMS[self.title_to_id[self.algorithm.get()]]
        parameters = {}
        for key, (label, variable, choices) in self.parameters.items():
            try:
                value = choices[variable.get()] if choices else float(variable.get().strip().replace(",", "."))
                parameters[key] = algorithm.parameters[key].validate(value)
            except (ValueError, KeyError):
                self.error.set(f"Проверьте поле «{label}». Допустимые значения указаны в подсказке.")
                return
        try:
            probability = float(self.probability.get().strip().replace(",", "."))
            if not 0 <= probability <= 1:
                raise ValueError
        except ValueError:
            self.error.set("Введите вероятность от 0 до 1.")
            return
        try:
            algorithm.resolve(parameters, None, False)
        except ValueError:
            self.error.set("Проверьте границы приближения мозаики." if algorithm.name == "Mosaic"
                           else "Удвоенная ширина перехода должна быть меньше сторон патча.")
            return
        step = {"name": algorithm.name, "parameters": parameters,
                "modality": self.modality_values.get(self.modality.get(), "all"),
                "probability": probability}
        if self.previous_step.get("sample") and self.previous_step["name"] == algorithm.name:
            step["sample"] = True
        if self.save_callback(step, self):
            self.destroy()

    def destroy(self):
        super().destroy()
        self.parameters.clear()
        self.algorithm = self.probability = self.modality = self.error = None
        self.save_callback = None
