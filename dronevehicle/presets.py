from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .jobs import locked_run
from .messages import error_message
from .pipeline import profile_config, validate_config


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    steps: tuple
    built_in: bool = False

    def settings(self, seed):
        steps = [deepcopy(step) for enabled, step in self.steps if enabled]
        return profile_config(profile="custom") | {"seed": seed, "steps": steps}


DEFAULT_PRESET = "noise"
MISSING = object()


def built_in_presets():
    return (
        Preset("original", "Без обработки", (), True),
        Preset(DEFAULT_PRESET, "Лёгкое зашумление", ((True, {
            "name": "GaussianNoise", "parameters": {"sigma_rgb": 8, "sigma_ir": 2},
        }),), True),
        Preset("rotate", "Поворот на 90°", ((True, {
            "name": "Rotate", "parameters": {"angle": 90},
        }),), True),
        Preset("sharpness", "Подчеркнуть контуры", ((True, {
            "name": "GradientSharpen", "parameters": {"mode": "sobel", "k": 0.4},
        }),), True),
        Preset("lift_shadows", "Осветление тёмных кадров RGB", ((True, {
            "name": "YIQAugmentation", "parameters": {"y_shift": 0.04}, "modality": "rgb",
        }),), True),
        Preset("denoise_detail", "Подавление шума с усилением контуров", (
            (True, {"name": "MedianFilter", "parameters": {"size": 3}}),
            (True, {"name": "GradientSharpen", "parameters": {"mode": "sobel", "k": 0.25}}),
        ), True),
        Preset("equalize_contrast", "Повышение контраста RGB и ИК", ((True, {
            "name": "HistogramEqualization",
        }),), True),
    )


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return MISSING


def preferences_path(dataset_path):
    return Path(dataset_path).resolve().with_suffix(".ui.json")


def initial_preset_folder(dataset_path):
    path = preferences_path(dataset_path)
    preferences = read_json(path)
    if preferences is MISSING:
        return path.parent
    folder = preferences.get("preset_folder") if isinstance(preferences, dict) else None
    if not isinstance(folder, str) or not folder:
        raise ValueError(f"В файле «{path.name}» не указана папка пресетов.")
    return (path.parent / folder).resolve()


def remember_preset_folder(dataset_path, folder):
    atomic_json(preferences_path(dataset_path), {"preset_folder": str(Path(folder).resolve())})


class PresetStore:
    def __init__(self, folder=None):
        self.presets = {preset.key: preset for preset in built_in_presets()}
        self.selected = DEFAULT_PRESET
        self.folder = Path(folder).resolve() if folder is not None else None
        if self.folder is not None and not self.folder.is_dir():
            raise ValueError(f"Папка пресетов недоступна.\n{self.folder}")
        self.path = self.folder / "processing_presets.json" if self.folder is not None else None
        self.snapshot = read_json(self.path) if self.path is not None else MISSING
        if self.snapshot is not MISSING:
            self.load(self.snapshot)

    def load(self, state):
        if (not isinstance(state, dict) or state.get("version") != 1
                or not isinstance(state.get("presets"), list)):
            raise ValueError(f"Неизвестный формат пресетов в файле «{self.path.name}».")
        for index, value in enumerate(state["presets"], start=1):
            try:
                key, title, records = value["id"], value["title"], value["steps"]
                if not isinstance(key, str) or not key or key in self.presets:
                    raise ValueError("Повторяющийся или пустой идентификатор")
                title = self.valid_title(title)
                if not isinstance(records, list):
                    raise ValueError("Ожидается список шагов")
                steps = []
                for row in records:
                    if type(row.get("enabled")) is not bool:
                        raise ValueError("Для шага ожидается состояние «включён» или «выключен»")
                    if "sample" in row and type(row["sample"]) is not bool:
                        raise ValueError("Параметр sample должен быть логическим")
                    step = {key: deepcopy(item) for key, item in row.items() if key != "enabled"}
                    steps.append((row["enabled"], step))
                validate_config(profile_config(profile="custom") | {"steps": [step for _, step in steps]})
                self.presets[key] = Preset(key, title, tuple(steps))
            except (TypeError, KeyError, ValueError, AttributeError) as exc:
                raise ValueError(f"Ошибка в пресете № {index} из файла «{self.path.name}».\n{error_message(exc)}") from exc
        selected = state.get("selected")
        if isinstance(selected, str) and selected in self.presets:
            self.selected = selected

    def valid_title(self, title):
        if not isinstance(title, str) or not title.strip() or "\n" in title or "\r" in title:
            raise ValueError("Введите название пресета в одну строку.")
        title = title.strip()
        if any(title.casefold() == preset.title.casefold() for preset in self.presets.values()):
            raise ValueError("Пресет с таким названием уже есть.")
        return title

    def commit(self, presets, selected):
        state = {"version": 1, "selected": selected, "presets": [
            {"id": preset.key, "title": preset.title,
             "steps": [step | {"enabled": enabled} for enabled, step in preset.steps]}
            for preset in presets.values() if not preset.built_in
        ]}
        with locked_run(self.folder, lock_name=".processing_presets.lock"):
            if read_json(self.path) != self.snapshot:
                raise ValueError("Файл пресетов был изменён. Повторно откройте папку пресетов.")
            atomic_json(self.path, state)
        self.snapshot, self.presets, self.selected = state, presets, selected

    def select(self, key):
        if key in self.presets and key != self.selected:
            if self.path is None:
                self.selected = key
            else:
                self.commit(self.presets, key)

    def add(self, title, steps=()):
        if self.path is None:
            raise ValueError("Сначала выберите доступную папку пресетов.")
        validate_config(profile_config(profile="custom") | {"steps": [step for _, step in steps]})
        preset = Preset(uuid4().hex, self.valid_title(title), tuple(deepcopy(steps)))
        self.commit(self.presets | {preset.key: preset}, preset.key)
        return preset.key

    def remove(self, key):
        if self.presets[key].built_in:
            raise ValueError("Встроенный пресет нельзя удалить.")
        presets = {item: preset for item, preset in self.presets.items() if item != key}
        self.commit(presets, DEFAULT_PRESET if key == self.selected else self.selected)

    def set_steps(self, key, steps):
        preset = self.presets[key]
        if preset.built_in:
            raise ValueError("Для изменения встроенного пресета создайте его копию.")
        validate_config(profile_config(profile="custom") | {"steps": [step for _, step in steps]})
        updated = replace(preset, steps=tuple(deepcopy(steps)))
        self.commit(self.presets | {key: updated}, self.selected)
