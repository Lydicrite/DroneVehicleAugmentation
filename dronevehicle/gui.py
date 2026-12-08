from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .dataset import Dataset
from .domain import MODALITIES, ROOT
from .export import serialize
from .gui_controls import ALGORITHM_TITLES, FONT, MODALITY_NAMES, StepDialog, Tooltip, field
from .gui_images import ImageTile, display_image
from .jobs import batch, preview, save_preview
from .messages import SKIP_REASONS, drop_reason, error_message
from .pipeline import profile_config
from .presets import PresetStore, initial_preset_folder, remember_preset_folder


BATCH_PROFILES = {
    "Полный конвейер · случайный выбор": "full",
    "Только геометрия · случайный выбор": "geometry",
    "Исходные кадры": "baseline",
}
SPLIT_HELP = "Раздел датасета. train — обучение, val — валидация, test — тестирование."
SEED_HELP = "Целое число для генератора случайных преобразований. По умолчанию 8. Одинаковый seed воспроизводит результат."
STEP_STATUS = {"applied": "применён", "skipped": "пропущен", "rejected": "отклонён"}


class Application:
    def __init__(self, window, dataset_path):
        self.window = window
        window.title("DroneVehicle · аугментация пар RGB и ИК")
        window.geometry("1420x900")
        window.minsize(1000, 690)
        default_seed = str(profile_config()["seed"])
        self.dataset_path = tk.StringVar(value=str(Path(dataset_path).resolve()))
        self.preset_path = tk.StringVar()
        self.split = tk.StringVar(value="train")
        self.pair_id = tk.StringVar()
        self.seed = tk.StringVar(value=default_seed)
        self.preset_name = tk.StringVar()
        self.preset_note = tk.StringVar()
        self.batch_split = tk.StringVar(value="train")
        self.batch_profile = tk.StringVar(value=next(iter(BATCH_PROFILES)))
        self.batch_seed = tk.StringVar(value=default_seed)
        self.outputs = tk.StringVar(value="1")
        self.limit = tk.StringVar()
        self.output_folder = tk.StringVar()
        self.status = tk.StringVar(value="Загрузка индекса…")
        self.batch_status = tk.StringVar(value="Готово к запуску")
        self.events = Queue()
        self.store = PresetStore()
        self.dataset = self.last = self.task = self.pending_dataset = None
        self.preview_job = None
        self.preview_pending = False
        self.preview_revision = 0
        self.closing = False
        self.blocks = {}
        self.make_widgets()
        self.pair_id.trace_add("write", self.queue_preview)
        self.seed.trace_add("write", self.queue_preview)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.event_job = self.window.after(60, self.drain_events)
        self.request_dataset(dataset_path)

    def make_widgets(self):
        style = ttk.Style(self.window)
        style.configure("Controls.TButton", font=FONT, padding=(9, 6))
        style.configure("Main.TNotebook.Tab", font=FONT, padding=(16, 8))
        header = ttk.Frame(self.window, padding=(14, 10, 14, 6))
        header.pack(fill="x")
        header.columnconfigure(1, weight=1)
        for row, label, variable, button, command, help_text in (
            (0, "Профиль импорта", self.dataset_path, "Открыть…", self.choose_dataset,
             "JSON-файл с путями к изображениям и разметке. При смене профиля индекс и предпросмотр обновятся."),
            (1, "Папка пресетов", self.preset_path, "Выбрать папку…", self.choose_preset_folder,
             "Пользовательские пресеты сохраняются в processing_presets.json. По умолчанию рядом с профилем импорта."),
        ):
            caption = ttk.Label(header, text=label)
            caption.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
            entry = ttk.Entry(header, textvariable=variable, state="readonly")
            entry.grid(row=row, column=1, sticky="ew", pady=3)
            control = ttk.Button(header, text=button, command=command, width=17)
            control.grid(row=row, column=2, padx=(8, 0), pady=3)
            for widget in (caption, entry, control):
                Tooltip(widget, help_text)
        footer = ttk.Frame(self.window, padding=(14, 6))
        footer.pack(side="bottom", fill="x")
        ttk.Label(footer, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(footer, text="Отменить операцию", command=self.cancel_task)
        self.cancel_button.pack(side="right")
        Tooltip(self.cancel_button, "Останавливает вычисление. Уже сохранённые результаты остаются на диске.")

        self.tabs = ttk.Notebook(self.window, style="Main.TNotebook")
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 4))
        single = ttk.Frame(self.tabs, padding=10)
        bulk = ttk.Frame(self.tabs, padding=14)
        self.tabs.add(single, text="Одиночный просмотр")
        self.tabs.add(bulk, text="Пакетная обработка")
        self.make_preview_tab(single)
        self.make_batch_tab(bulk)
        self.refresh_presets()

    def action(self, parent, label, command, help_text):
        button = ttk.Button(parent, text=label, command=command, style="Controls.TButton")
        Tooltip(button, help_text)
        return button

    def make_preview_tab(self, parent):
        pane = ttk.Panedwindow(parent, orient="horizontal")
        pane.pack(fill="both", expand=True)
        controls = ttk.Frame(pane, padding=(4, 4, 12, 4))
        viewer = ttk.Frame(pane, padding=(8, 0, 0, 0))
        pane.add(controls, weight=0)
        pane.add(viewer, weight=1)
        controls.columnconfigure(0, weight=1, minsize=345)
        controls.rowconfigure(5, weight=1, minsize=105)

        ttk.Label(controls, text="Пресет обработки", font=FONT).grid(row=0, column=0, sticky="w")
        self.preset_box = ttk.Combobox(controls, textvariable=self.preset_name, state="readonly",
                                       font=FONT, width=29)
        self.preset_box.grid(row=1, column=0, sticky="ew", pady=(5, 6))
        self.preset_box.bind("<<ComboboxSelected>>", self.select_preset)
        Tooltip(self.preset_box, "Выбранный пресет сразу применяется к показанной паре. Встроенные пресеты доступны всегда.")
        preset_actions = ttk.Frame(controls)
        preset_actions.grid(row=2, column=0, sticky="ew")
        preset_actions.columnconfigure((0, 1), weight=1)
        self.action(preset_actions, "Добавить новый", self.add_preset,
                    "Создаёт именованную копию выбранного пресета. Для пустого пресета выберите «Без обработки».").grid(
                        row=0, column=0, sticky="ew", padx=(0, 4))
        self.delete_preset_button = self.action(
            preset_actions, "Удалить выбранный", self.remove_preset,
            "Удаляет выбранный пользовательский пресет из файла. Встроенные пресеты защищены.")
        self.delete_preset_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        ttk.Label(controls, textvariable=self.preset_note, wraplength=330).grid(
            row=3, column=0, sticky="w", pady=(6, 9))

        ttk.Label(controls, text="Шаги обработки", font=FONT).grid(row=4, column=0, sticky="w", pady=(0, 4))
        list_panel = ttk.Frame(controls)
        list_panel.grid(row=5, column=0, sticky="nsew")
        list_panel.columnconfigure(0, weight=1)
        list_panel.rowconfigure(0, weight=1)
        self.step_list = tk.Listbox(list_panel, height=8, width=1, font=FONT, exportselection=False,
                                    activestyle="none", highlightthickness=1)
        self.step_list.grid(row=0, column=0, sticky="nsew")
        sy = ttk.Scrollbar(list_panel, orient="vertical", command=self.step_list.yview)
        sx = ttk.Scrollbar(list_panel, orient="horizontal", command=self.step_list.xview)
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        self.step_list.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.step_list.bind("<Double-Button-1>", self.edit_clicked_step)
        self.step_list.bind("<Return>", lambda _: self.edit_selected_step())
        self.step_list.bind("<<ListboxSelect>>", lambda _: self.update_step_buttons())
        Tooltip(self.step_list, "Шаги выполняются сверху вниз. Дважды щёлкните строку, чтобы изменить её параметры.")

        step_actions = ttk.Frame(controls)
        step_actions.grid(row=6, column=0, sticky="ew", pady=(7, 5))
        step_actions.columnconfigure((0, 1, 2, 3), weight=1)
        self.step_buttons = {}
        for column, (key, text, command, description) in enumerate((
            ("up", "↑", lambda: self.change_step("up"), "Переместить выбранный шаг выше."),
            ("down", "↓", lambda: self.change_step("down"), "Переместить выбранный шаг ниже."),
            ("toggle", "Вкл. / выкл.", lambda: self.change_step("toggle"),
             "Переключить выполнение выбранного шага. Его параметры и позиция сохраняются."),
            ("delete", "Удалить", lambda: self.change_step("delete"), "Удалить выбранный шаг из пресета."),
        )):
            button = self.action(step_actions, text, command, description)
            if key in {"up", "down"}:
                button.configure(width=4)
            button.grid(row=0, column=column, sticky="ew", padx=(0, 5) if column < 3 else 0)
            self.step_buttons[key] = button
        self.add_step_button = self.action(
            controls, "Добавить шаг", self.add_step,
            "Открывает форму выбора алгоритма, его параметров, модальности и вероятности.")
        self.add_step_button.grid(row=7, column=0, sticky="ew", pady=(0, 9))

        settings = ttk.Frame(controls)
        settings.grid(row=8, column=0, sticky="ew")
        settings.columnconfigure(1, weight=1)
        self.split_box = field(settings, 0, "Раздел", self.split, SPLIT_HELP, ())
        self.split_box.bind("<<ComboboxSelected>>", lambda _: self.update_ids())
        self.id_box = field(settings, 1, "Пара", self.pair_id,
                            "Выберите пару или введите её ID из списка, например 00001. Изображения обновятся автоматически.",
                            (), editable=True)
        field(settings, 2, "Seed", self.seed, SEED_HELP)
        self.action(controls, "Обновить предпросмотр", lambda: self.queue_preview(delay=0),
                    "Повторить просмотр текущей пары. При изменении настроек он обновляется автоматически.").grid(
                        row=9, column=0, sticky="ew", pady=(6, 4))
        self.save_button = self.action(controls, "Сохранить результат…", self.save_current,
                                       "Сохраняет показанный результат, обе разметки YOLO TXT и протокол.")
        self.save_button.grid(row=10, column=0, sticky="ew")

        grid = ttk.Frame(viewer)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure((0, 1), weight=1, uniform="tile")
        grid.rowconfigure((0, 1), weight=1, uniform="tile")
        self.tiles = {}
        status = self.status
        for row, (mode, caption) in enumerate((("rgb", "RGB"), ("ir", "ИК"))):
            for col, (phase, label) in enumerate((("before", "До"), ("after", "После"))):
                tile = ImageTile(grid, f"{caption} · {label}",
                                 lambda: status.set("Изображение скопировано в буфер обмена"))
                tile.grid(row=row, column=col, sticky="nsew", padx=4, pady=4)
                self.tiles[mode, phase] = tile
        notebook = ttk.Notebook(viewer)
        notebook.pack(fill="x", padx=4, pady=(5, 0))
        for name, explanation in (
            ("labels_rgb", "YOLO TXT после обработки для RGB. Строка содержит класс, центр, ширину и высоту."),
            ("labels_ir", "YOLO TXT после обработки для ИК. Координаты нормированы к размерам результата."),
            ("Журнал", "Порядок применения шагов, источники и причины пропусков."),
        ):
            panel = ttk.Frame(notebook)
            notebook.add(panel, text=name)
            box = self.text_panel(panel, name, 5)
            Tooltip(box, explanation)

    def make_batch_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)
        options = ttk.Labelframe(parent, text="Настройки обработки", padding=14)
        options.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        options.columnconfigure(1, weight=1)
        self.batch_split_box = field(options, 0, "Раздел", self.batch_split, SPLIT_HELP, ())
        self.batch_preset_box = field(options, 1, "Режим обработки", self.batch_profile,
                                      "Выберите готовый случайный профиль или именованный пресет с одиночной вкладки.", ())
        seed = field(options, 2, "Seed", self.batch_seed, SEED_HELP)
        outputs = field(options, 3, "Выходов на пару", self.outputs,
                        "Целое число от 1. По умолчанию 1. При нескольких выходах создаются отдельные варианты пары.")
        limit = field(options, 4, "Лимит пар", self.limit,
                      "Оставьте поле пустым для всего раздела. Например, 20 обрабатывает первые 20 полных пар.")
        for control in (self.batch_split_box, self.batch_preset_box, seed, outputs, limit):
            control.grid_configure(sticky="w")
        self.batch_preset_box.configure(width=42)
        field(options, 5, "Папка результатов", self.output_folder,
              "Введите путь или выберите папку. Для нового запуска нужна пустая папка вне исходного датасета.")
        self.action(options, "Выбрать…", self.choose_output,
                    "Открыть диалог выбора папки для изображений, разметки и отчёта.").grid(
                        row=5, column=2, padx=(8, 0))
        self.batch_button = self.action(options, "Обработать и сохранить", self.start_batch,
                                        "Запускает обработку выбранного раздела с указанными настройками.")
        self.batch_button.grid(row=6, column=1, sticky="w", pady=(9, 0))

        log = ttk.Labelframe(parent, text="Ход обработки", padding=10)
        log.grid(row=1, column=0, sticky="nsew")
        self.progress = ttk.Progressbar(log, mode="determinate")
        self.progress.pack(fill="x")
        Tooltip(self.progress, "Доля просмотренных заданий от общего числа вариантов.")
        ttk.Label(log, textvariable=self.batch_status).pack(anchor="w", pady=8)
        Tooltip(self.text_panel(log, "batch", 10), "Здесь отображаются прогресс и диагностические сообщения пакета.")

    def text_panel(self, parent, key, height):
        panel = ttk.Frame(parent)
        panel.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(panel, orient="vertical")
        box = tk.Text(panel, height=height, width=32, wrap="none",
                      yscrollcommand=scroll.set, state="disabled")
        scroll.config(command=box.yview)
        scroll.pack(side="right", fill="y")
        box.pack(fill="both", expand=True)
        self.blocks[key] = box
        return box

    def write_text(self, key, value, append=False):
        box = self.blocks[key]
        box.config(state="normal")
        if not append:
            box.delete("1.0", "end")
        box.insert("end", value)
        if append:
            box.see("end")
        box.config(state="disabled")

    @property
    def preset(self):
        return self.store.presets[self.store.selected]

    def refresh_presets(self, index=None):
        self.preset_keys = tuple(self.store.presets)
        self.preset_box.configure(values=tuple(item.title for item in self.store.presets.values()))
        self.preset_box.current(self.preset_keys.index(self.store.selected))
        self.preset_note.set("Встроенный · изменения сохраняются в копию" if self.preset.built_in
                             else "Пользовательский · изменения сохраняются автоматически")
        self.delete_preset_button.state(["disabled"] if self.preset.built_in else ["!disabled"])
        self.batch_presets = {f"Пресет · {item.title}": item.key for item in self.store.presets.values()}
        choices = (*BATCH_PROFILES, *self.batch_presets)
        self.batch_preset_box.configure(values=choices)
        if self.batch_profile.get() not in choices:
            self.batch_profile.set(choices[0])
        self.step_list.delete(0, "end")
        for enabled, step in self.preset.steps:
            action = ALGORITHM_TITLES[step["name"]]
            mode = step.get("modality", "all")
            suffix = f" · {MODALITY_NAMES[mode]}" if mode != "all" else ""
            self.step_list.insert("end", f"{'✓' if enabled else '○'}  {action}{suffix}")
        if self.preset.steps and index is not None:
            index = min(index, len(self.preset.steps) - 1)
            self.step_list.selection_set(index)
            self.step_list.see(index)
        self.update_step_buttons()

    def select_preset(self, _event=None):
        index = self.preset_box.current()
        if index < 0:
            return
        try:
            self.store.select(self.preset_keys[index])
        except (ValueError, OSError) as exc:
            self.show_preset_error(exc)
        self.refresh_presets()
        self.queue_preview()

    def prompt_title(self, initial, parent=None):
        return simpledialog.askstring("Новый пресет", "Название пресета", initialvalue=initial,
                                     parent=parent or self.window)

    def add_preset(self):
        title = self.prompt_title(f"Копия — {self.preset.title}")
        if title is None:
            return
        try:
            self.store.add(title, self.preset.steps)
        except (ValueError, OSError) as exc:
            self.show_preset_error(exc)
            return
        self.refresh_presets()
        self.queue_preview()

    def remove_preset(self):
        if self.preset.built_in:
            return
        if not messagebox.askyesno("Удалить пресет", f"Удалить «{self.preset.title}»?", parent=self.window):
            return
        try:
            self.store.remove(self.preset.key)
        except (ValueError, OSError) as exc:
            self.show_preset_error(exc)
            return
        self.refresh_presets()
        self.queue_preview()

    def show_preset_error(self, exc, parent=None):
        messagebox.showerror("Пресеты обработки", error_message(exc), parent=parent or self.window)

    def choose_preset_folder(self):
        folder = filedialog.askdirectory(initialdir=self.preset_path.get() or Path(self.dataset_path.get()).parent,
                                         title="Папка пресетов обработки", parent=self.window, mustexist=True)
        if folder:
            try:
                store = PresetStore(folder)
            except (ValueError, OSError) as exc:
                self.show_preset_error(exc)
                return
            self.use_store(store)
            try:
                remember_preset_folder(self.dataset_path.get(), store.folder)
            except OSError as exc:
                self.preset_note.set("Папка пресетов подключена для текущего запуска")
                self.write_text("Журнал", "Не удалось запомнить папку пресетов для следующего запуска.\n"
                                + error_message(exc) + "\n")
            self.queue_preview()

    def use_store(self, store):
        self.store = store
        self.preset_path.set(str(store.folder) if store.folder else "")
        self.refresh_presets()

    def select_initial_store(self, dataset_path):
        try:
            store = PresetStore(initial_preset_folder(dataset_path))
        except (ValueError, OSError) as exc:
            self.use_store(PresetStore())
            self.write_text("Журнал", f"Не удалось загрузить пресеты.\n{error_message(exc)}\n")
            self.preset_note.set("Папка пресетов недоступна · выберите другую в верхней панели")
        else:
            self.use_store(store)

    def selected_step(self):
        selection = self.step_list.curselection()
        return selection[0] if selection else None

    def update_step_buttons(self):
        index = self.selected_step()
        active = {
            "up": index is not None and index > 0,
            "down": index is not None and index + 1 < len(self.preset.steps),
            "toggle": index is not None,
            "delete": index is not None,
        }
        for key, button in self.step_buttons.items():
            button.state(["!disabled"] if active[key] else ["disabled"])

    def save_steps(self, steps, index, parent=None):
        store, preset = self.store, self.preset
        try:
            if preset.built_in:
                title = self.prompt_title(f"Копия — {preset.title}", parent)
                if title is None:
                    return False
                if self.store is not store or store.selected != preset.key:
                    raise ValueError("Активный пресет изменился. Откройте форму ещё раз.")
                store.add(title, steps)
            else:
                store.set_steps(preset.key, steps)
        except (ValueError, OSError) as exc:
            self.show_preset_error(exc, parent)
            return False
        self.refresh_presets(index)
        self.queue_preview()
        return True

    def change_step(self, action):
        index = self.selected_step()
        if index is None:
            return
        steps = list(self.preset.steps)
        if action in {"up", "down"}:
            destination = index + (-1 if action == "up" else 1)
            if not 0 <= destination < len(steps):
                return
            steps[index], steps[destination] = steps[destination], steps[index]
            index = destination
        elif action == "toggle":
            enabled, step = steps[index]
            steps[index] = (not enabled, step)
        else:
            del steps[index]
        self.save_steps(steps, index)

    def add_step(self):
        self.edit_step(self.add_step_button)

    def edit_clicked_step(self, event):
        if self.preset.steps:
            index = self.step_list.nearest(event.y)
            bounds = self.step_list.bbox(index)
            if bounds and bounds[1] <= event.y < bounds[1] + bounds[3]:
                self.edit_step(self.step_list, index, bounds[1])
        return "break"

    def edit_selected_step(self):
        index = self.selected_step()
        if index is not None:
            self.step_list.see(index)
            self.step_list.update_idletasks()
            bounds = self.step_list.bbox(index)
            if bounds:
                self.edit_step(self.step_list, index, bounds[1])

    def edit_step(self, sender, index=None, row_y=0):
        store, preset = self.store, self.preset
        steps = list(preset.steps)
        step = steps[index][1] if index is not None else None

        def save(value, dialog):
            if self.store is not store or self.preset is not preset:
                self.show_preset_error("Активный пресет изменился. Откройте форму ещё раз.", dialog)
                return False
            updated = steps.copy()
            if index is None:
                updated.append((True, value))
            else:
                updated[index] = (updated[index][0], value)
            return self.save_steps(updated, len(steps) if index is None else index, dialog)

        StepDialog(self.window, sender, save, step, row_y)

    def choose_dataset(self):
        path = filedialog.askopenfilename(initialdir=Path(self.dataset_path.get()).parent,
                                          filetypes=(("Профиль импорта", "*.json"),), parent=self.window)
        if path:
            self.request_dataset(path)

    def request_dataset(self, path):
        self.pending_dataset = Path(path).resolve()
        self.invalidate_preview()
        self.start_pending()

    def use_dataset(self, dataset):
        self.dataset = dataset
        self.dataset_path.set(str(dataset.path))
        self.select_initial_store(dataset.path)
        splits = tuple(split for split in dataset.index if dataset.ids(split))
        self.split_box.configure(values=splits)
        self.batch_split_box.configure(values=splits)
        for variable in (self.split, self.batch_split):
            if variable.get() not in splits:
                variable.set(splits[0] if splits else "")
        self.update_ids()

    def update_ids(self):
        ids = self.dataset.ids(self.split.get()) if self.dataset is not None else ()
        self.id_box.configure(values=ids)
        self.pair_id.set(ids[0] if ids else "")
        self.clear_images()
        if not ids:
            self.status.set("В разделе нет полных пар")

    def clear_images(self):
        self.last = None
        for tile in self.tiles.values():
            tile.set_image(None)
        for mode in MODALITIES:
            self.write_text(f"labels_{mode}", "")

    def invalidate_preview(self):
        self.preview_revision += 1
        self.preview_pending = False
        if self.preview_job is not None:
            self.window.after_cancel(self.preview_job)
            self.preview_job = None
        if self.task and self.task[0] == "preview":
            self.task[1].set()
        self.update_actions()

    def queue_preview(self, *_change, delay=180):
        if self.closing:
            return
        self.invalidate_preview()
        if self.dataset is not None:
            self.preview_job = self.window.after(delay, self.request_preview)

    def request_preview(self):
        self.preview_job = None
        self.preview_pending = True
        self.start_pending()

    def start_pending(self):
        if self.task is not None or self.closing:
            return
        if self.pending_dataset is not None:
            path, self.pending_dataset = self.pending_dataset, None
            self.start_worker("dataset", "Загрузка индекса…", lambda _: Dataset(path))
        elif self.preview_pending:
            self.preview_pending = False
            self.start_preview()

    def start_preview(self):
        dataset = self.dataset
        split, pair_id = self.split.get(), self.pair_id.get().strip()
        if pair_id not in dataset.index.get(split, {}):
            self.status.set("Введите ID из списка пар" if dataset.ids(split) else "В разделе нет полных пар")
            return
        try:
            settings = self.preset.settings(int(self.seed.get()))
        except ValueError:
            self.status.set("Seed должен быть целым числом")
            return
        revision = self.preview_revision

        def process(cancelled):
            original, result = preview(dataset, settings, split, pair_id, cancelled=cancelled.is_set)
            return dataset, settings, original, result

        self.start_worker("preview", f"Предпросмотр {split}/{pair_id}…", process, revision)

    def save_current(self):
        if self.task or self.last is None or self.last[0] != self.preview_revision:
            return
        directory = filedialog.askdirectory(initialdir=ROOT, parent=self.window, title="Папка результата")
        if directory and self.last is not None and self.last[0] == self.preview_revision and not self.task:
            _, (dataset, settings, original, result) = self.last
            self.start_worker("saved", "Сохранение…",
                              lambda _: save_preview(directory, dataset, settings, original, result))

    def choose_output(self):
        folder = filedialog.askdirectory(initialdir=self.output_folder.get() or ROOT, parent=self.window,
                                         title="Папка результатов")
        if folder:
            self.output_folder.set(folder)

    def start_batch(self):
        if self.task or self.dataset is None:
            return
        try:
            name, seed = self.batch_profile.get(), int(self.batch_seed.get())
            if name in BATCH_PROFILES:
                config = profile_config(profile=BATCH_PROFILES[name]) | {"seed": seed}
            else:
                config = self.store.presets[self.batch_presets[name]].settings(seed)
            limit = int(self.limit.get()) if self.limit.get().strip() else None
            outputs = int(self.outputs.get())
            if outputs < 1 or (limit is not None and limit < 1):
                raise ValueError
        except ValueError:
            messagebox.showerror("Параметры", "Проверьте Seed, лимит пар и число выходов.", parent=self.window)
            return
        if not self.output_folder.get().strip():
            self.choose_output()
        folder = self.output_folder.get().strip()
        if not folder or self.task:
            return
        dataset, split = self.dataset, self.batch_split.get()
        self.progress["value"] = 0
        self.write_text("batch", "")
        self.batch_status.set("Подготовка…")
        events = self.events

        def progress(index, total, status):
            events.put(("progress", (index, total, status)))

        self.start_worker("batch", "Пакетная обработка…",
                          lambda stop: batch(dataset, config, split, folder, outputs, limit,
                                             progress, stop.is_set))

    def start_worker(self, kind, status, work, revision=None):
        stop = Event()
        events = self.events
        self.task = (kind, stop)
        self.status.set(status)
        self.update_actions()

        def execute():
            try:
                value = work(stop)
            except Exception as exc:
                events.put(("finished", (kind, revision, None, exc)))
            else:
                events.put(("finished", (kind, revision, value, None)))

        Thread(target=execute, daemon=True).start()

    def cancel_task(self):
        if self.task:
            kind, stop = self.task
            if kind == "preview":
                self.invalidate_preview()
            stop.set()
            self.status.set("Отмена операции…")

    def update_actions(self):
        valid = self.last is not None and self.last[0] == self.preview_revision
        self.save_button.state(["!disabled"] if valid and not self.task else ["disabled"])
        batch_ready = self.dataset is not None and self.batch_split.get() and not self.task
        self.batch_button.state(["!disabled"] if batch_ready else ["disabled"])
        cancellable = self.task and self.task[0] in {"preview", "batch"} and not self.task[1].is_set()
        self.cancel_button.state(["!disabled"] if cancellable else ["disabled"])

    def drain_events(self):
        self.event_job = None
        for _ in range(60):
            try:
                event, value = self.events.get_nowait()
            except Empty:
                break
            if event == "progress":
                index, total, status = value
                line = f"{index}/{total} · {status}"
                self.progress.configure(maximum=total, value=index)
                self.batch_status.set(line)
                self.write_text("batch", line + "\n", append=True)
            else:
                self.finish_worker(*value)
        if self.closing and self.task is None:
            self.window.destroy()
        else:
            self.event_job = self.window.after(60, self.drain_events)

    def finish_worker(self, kind, revision, value, error):
        self.task = None
        if self.closing:
            return
        if kind == "preview" and revision != self.preview_revision:
            if not self.preview_pending and self.preview_job is None and self.pending_dataset is None:
                self.status.set("Предпросмотр отменён")
        elif error is not None:
            block = "batch" if kind == "batch" else "Журнал"
            message = error_message(error)
            self.write_text(block, message + "\n", append=True)
            self.status.set(message)
            if kind == "batch":
                self.batch_status.set("Обработка прервана")
        elif kind == "dataset":
            self.use_dataset(value)
        elif kind == "preview":
            self.show_preview(revision, value)
        elif kind == "batch":
            caption = "Пакет остановлен" if value.get("cancelled") else "Пакет завершён"
            outcomes = {"completed": "сохранено", "rejected": "отклонено", "error": "ошибок"}
            details = ", ".join(f"{outcomes.get(key, key)} {count}" for key, count in value["pairs"].items())
            self.batch_status.set(f"{caption} · {details}" if details else caption)
            self.status.set(self.batch_status.get())
        elif kind == "saved":
            self.status.set("Предпросмотр сохранён")
        self.update_actions()
        self.start_pending()

    def show_preview(self, revision, value):
        self.last = (revision, value)
        dataset, _, original, result = value
        for mode in MODALITIES:
            for phase, pair in (("before", original), ("after", result.pair)):
                self.tiles[mode, phase].set_image(display_image(pair, mode), pair.labels[mode], dataset.classes)
            self.write_text(f"labels_{mode}", serialize(result.pair.labels[mode], result.pair.size, dataset.classes))
        lines = ["Источники: " + ", ".join(result.pair.sources)]
        lines.extend(f"{MODALITY_NAMES[mode]}: {len(original.labels[mode])} → {len(result.pair.labels[mode])}"
                     for mode in MODALITIES)
        for step in result.attempts[-1]:
            details = []
            if "reason" in step:
                details.append(SKIP_REASONS.get(step["reason"], step["reason"]))
            for mode, counts in step.get("dropped", {}).items():
                if counts:
                    summary = ", ".join(f"{drop_reason(code)}: {total}" for code, total in counts.items())
                    details.append(f"{MODALITY_NAMES[mode]}: {summary}")
            name = ALGORITHM_TITLES[step["name"]]
            modality = MODALITY_NAMES.get(step["modality"], "пара")
            lines.append(" · ".join((f"{name} ({modality})", STEP_STATUS[step["status"]], *details)))
        self.write_text("Журнал", "\n".join(lines))
        self.status.set(f"Предпросмотр · {original.split}/{original.pair_id} · {self.preset.title}")

    def close(self):
        self.closing = True
        if self.preview_job is not None:
            self.window.after_cancel(self.preview_job)
            self.preview_job = None
        if self.task:
            self.task[1].set()
            self.status.set("Завершение текущей операции…")
        else:
            if self.event_job is not None:
                self.window.after_cancel(self.event_job)
            self.window.destroy()


def launch(dataset_path):
    root = tk.Tk()
    root.report_callback_exception = lambda _, error, __: messagebox.showerror(
        "Ошибка интерфейса", error_message(error), parent=root)
    Application(root, Path(dataset_path))
    root.mainloop()
