from dataclasses import dataclass, replace
import hashlib
import json
import math
from numbers import Real

import numpy as np

from .augmentations import color, composition, filters, noise, spatial
from .domain import MODALITIES, ROOT


@dataclass(frozen=True)
class Parameter:
    default: object
    bounds: tuple | None = None
    choices: tuple | None = None
    integer: bool = False

    def validate(self, value):
        if self.choices is not None:
            if value not in self.choices:
                raise ValueError(f"Недопустимое значение {value!r}. Доступные варианты: {self.choices}.")
        elif (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
              or not self.bounds[0] <= value <= self.bounds[1]
              or (self.integer and int(value) != value)):
            kind = "целое число" if self.integer else "число"
            raise ValueError(f"Ожидалось {kind} от {self.bounds[0]} до {self.bounds[1]}. Получено {value!r}.")
        return int(value) if self.integer else value

    def pick(self, rng):
        if self.choices:
            return self.choices[int(rng.integers(len(self.choices)))]
        low, high = self.bounds
        if self.integer:
            return int(rng.integers(low, high + 1))
        return float(rng.uniform(low, high))


@dataclass(frozen=True)
class Algorithm:
    name: str
    title: str
    kind: str
    modalities: tuple
    parameters: dict
    box_effect: str

    def describe(self, probability=1.0, selection_weight=1.0):
        return {"class_name": self.name, "title": self.title, "probability": probability,
                "selection_weight": selection_weight, "modalities": self.modalities,
                "parameters": {key: vars(value) for key, value in self.parameters.items()},
                "additional_pairs": {"Mosaic": 3, "AlphaPatchMix": 1}.get(self.name, 0),
                "box_effect": self.box_effect, "deterministic_for_seed": True}

    def resolve(self, values, rng, sample):
        unknown = values.keys() - self.parameters.keys()
        if unknown:
            raise ValueError(f"Неизвестные параметры шага «{self.title}»: {', '.join(sorted(unknown))}.")
        result = {}
        for key, spec in self.parameters.items():
            if key in values:
                value = values[key]
            elif sample:
                value = spec.pick(rng)
            else:
                value = spec.default
            result[key] = spec.validate(value)
        if self.name == "Mosaic" and result["zoom_min"] > result["zoom_max"]:
            raise ValueError("Минимальное приближение мозаики превышает максимальное.")
        if self.name == "AlphaPatchMix" and 2 * result["border"] >= min(result["width"], result["height"]):
            raise ValueError("Удвоенная ширина перехода должна быть меньше каждой стороны вставленного участка.")
        return result


def number(default, low, high, *, integer=False):
    return Parameter(default, bounds=(low, high), integer=integer)


def choice(default, *values):
    return Parameter(default, choices=values)


def algorithm(name, title, kind="photo", modes=MODALITIES, **parameters):
    effect = {"photo": "Координаты рамок сохраняются", "geometry": "Рамки преобразуются и обрезаются",
              "composition": "Рамки переносятся, заменяются и проверяются",
              "density": "Проверяется количество объектов"}[kind]
    return Algorithm(name, title, kind, modes, parameters, effect)


ALGORITHMS = {item.name: item for item in (
    algorithm("GaussianNoise", "Шум Гаусса", sigma_rgb=number(8, 3, 14), sigma_ir=number(2, 1, 3)),
    algorithm("RayleighNoise", "Шум Рэлея", modes=("ir",), scale=number(6, 2, 10)),
    algorithm("ExponentialNoise", "Экспоненциальный шум", modes=("ir",), scale=number(9, 4, 14)),
    algorithm("MeanFilter", "Усредняющий фильтр", size=choice(3, 3, 5)),
    algorithm("GaussianFilter", "Фильтр Гаусса", sigma=number(1.0, 0.5, 1.8)),
    algorithm("MedianFilter", "Медианный фильтр", size=choice(3, 3)),
    algorithm("HistogramEqualization", "Эквализация гистограммы"),
    algorithm("StatisticalColorTransfer", "Статистическая цветокоррекция", modes=("rgb",),
              blend=number(1.0, 0, 1)),
    algorithm("YIQAugmentation", "Аугментация YIQ", modes=("rgb",),
              y_shift=number(0, -0.08, 0.08), y_scale=number(1, 0.85, 1.15),
              i_scale=number(1, 0.85, 1.15), q_scale=number(1, 0.85, 1.15)),
    algorithm("ColorReduction", "RGB → Gray / Binary", modes=("rgb",),
              mode=choice("gray", "gray", "binary")),
    algorithm("ColorRestoration", "Восстановление цветности", modes=("rgb",),
              smoothing=number(1.0, 0.5, 2.0)),
    algorithm("GradientSharpen", "Собель / Превитт и нерезкое маскирование",
              mode=choice("sobel", "sobel", "prewitt"), k=number(0.4, 0.2, 0.6)),
    algorithm("AlphaPatchMix", "Смешение патчами с α-переходом", kind="composition",
              mode=choice("checkerboard", "checkerboard", "random"),
              width=number(64, 32, 96, integer=True), height=number(64, 32, 96, integer=True),
              border=number(8, 1, 47, integer=True), count=number(8, 1, 64, integer=True)),
    algorithm("Rotate", "Поворот", kind="geometry", angle=number(90, -360, 360)),
    algorithm("Scale", "Масштабирование", kind="geometry", factor=number(1.0, 0.8, 1.2)),
    algorithm("Translate", "Перенос", kind="geometry", x=number(0, -0.1, 0.1), y=number(0, -0.1, 0.1)),
    algorithm("FlipHorizontal", "Горизонтальное отражение", kind="geometry"),
    algorithm("FlipVertical", "Вертикальное отражение", kind="geometry"),
    algorithm("Shear", "Скос", kind="geometry", x=number(0, -10, 10), y=number(0, -10, 10)),
    algorithm("CropResize", "Кадрирование с приведением размера", kind="geometry",
              width=number(1, 0.7, 1), height=number(1, 0.7, 1), x=number(0.5, 0, 1), y=number(0.5, 0, 1)),
    algorithm("DensityLimit", "Контроль плотности", kind="density"),
    algorithm("Mosaic", "Mosaic 2 × 2", kind="composition",
              width=number(640, 4, 2048, integer=True), height=number(512, 4, 2048, integer=True),
              zoom_min=number(1.05, 1.0, 1.35), zoom_max=number(1.35, 1.0, 1.60)),
)}


def profile_config(path=ROOT / "config" / "pipeline.json", profile=None):
    config = json.loads(path.read_text(encoding="utf-8"))
    if profile is not None:
        config["profile"] = profile
    return config


def make_seed(*parts):
    serial = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(serial, digest_size=8).digest(), "big")


def full_plan(config, pair, ordinal, dataset=None):
    rng = np.random.default_rng(make_seed(config["seed"], pair.split, pair.pair_id, ordinal, "profile"))
    probabilities = config["probabilities"]
    profile, weights = config["profile"], config.get("weights", {})
    steps = []

    def weighted(choices):
        chances = np.asarray([weights.get(name, 1.0) for name in choices], dtype=float)
        if not len(chances) or not chances.any():
            return None
        return choices[int(rng.choice(len(choices), p=chances / chances.sum()))]

    if profile == "full":
        draw = rng.random()
        if draw < probabilities["Mosaic"]:
            steps.append({"name": "Mosaic"})
        elif draw < probabilities["Mosaic"] + probabilities["AlphaPatchMix"]:
            steps.append({"name": "AlphaPatchMix"})
    if profile == "geometry" or (profile == "full" and rng.random() < probabilities["geometry"]):
        name = weighted([item.name for item in ALGORITHMS.values() if item.kind == "geometry"])
        if name:
            steps.append({"name": name, "sample": True})
    if profile == "full":
        after_composition = any(ALGORITHMS[step["name"]].kind == "composition" for step in steps)
        for mode in MODALITIES:
            if rng.random() < probabilities["photometry"]:
                names = [item.name for item in ALGORITHMS.values()
                         if item.kind == "photo" and mode in item.modalities]
                if after_composition or not dataset.references_for_height(pair.split, pair.pair_id):
                    if "StatisticalColorTransfer" in names:
                        names.remove("StatisticalColorTransfer")
                name = weighted(names)
                if name:
                    steps.append({"name": name, "modality": mode, "sample": True})
    return steps


def validate_config(config):
    if config["profile"] not in {"baseline", "geometry", "full", "custom"}:
        raise ValueError(f"Неизвестный профиль обработки «{config['profile']}».")
    if config["profile"] == "custom" and not isinstance(config.get("steps"), list):
        raise ValueError("Для пользовательского профиля требуется список шагов steps.")
    bounds = (("visibility", 0, 1), ("min_side", 0, 2048), ("max_attempts", 1, 100))
    for key, low, high in bounds:
        number(low, low, high, integer=key == "max_attempts").validate(config[key])
    if not isinstance(config["seed"], int):
        raise ValueError("Начальное число генератора (seed) должно быть целым.")
    probabilities = config["probabilities"]
    for key in ("Mosaic", "AlphaPatchMix", "geometry", "photometry"):
        number(0, 0, 1).validate(probabilities[key])
    if probabilities["Mosaic"] + probabilities["AlphaPatchMix"] > 1:
        raise ValueError("Суммарная вероятность применения мозаики и смешения участков превышает 1.")
    for key, value in config.get("weights", {}).items():
        if key not in ALGORITHMS or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Недопустимый вес алгоритма «{key}» ({value}).")
    for step in config.get("steps", []):
        item = ALGORITHMS.get(step["name"])
        if item is None:
            raise ValueError(f"Неизвестный шаг «{step['name']}».")
        modality = step.get("modality", "all")
        if modality != "all" and (item.kind != "photo" or modality not in item.modalities):
            raise ValueError(f"Шаг «{item.title}» нельзя применить отдельно к модальности «{modality}».")
        item.resolve(step.get("parameters", {}), None, False)
        number(1, 0, 1).validate(step.get("probability", 1))


def photometry(name, image, mode, limit, p, rng, dataset, pair):
    extra = {}
    if name == "GaussianNoise":
        sigma = p["sigma_rgb"] * limit / 255 if mode == "rgb" else p["sigma_ir"] * limit / 100
        result, extra = noise.gaussian(image, rng, sigma), {"sigma_intensity": sigma}
    elif name in {"RayleighNoise", "ExponentialNoise"}:
        scale = p["scale"] * limit / 255
        sample = noise.rayleigh if name == "RayleighNoise" else noise.exponential
        result, extra = sample(image, rng, scale), {"scale_intensity": scale, "bias": "positive"}
    elif name == "MeanFilter":
        result = filters.mean(image, p["size"])
    elif name == "GaussianFilter":
        result = filters.gaussian(image, p["sigma"])
    elif name == "MedianFilter":
        result = filters.median(image)
    else:
        unit = image / limit
        if name == "HistogramEqualization":
            bins = int(limit) + 1 if mode == "ir" else 256
            if mode == "rgb":
                result = color.luminance_filter(unit, color.equalize)
            else:
                result = color.equalize(unit, bins)
        elif name == "StatisticalColorTransfer":
            refs = dataset.references_for_height(pair.split, pair.pair_id)
            groups = dataset.config.get("height_groups", {})
            height = groups.get(f"{pair.split}/{pair.pair_id}")
            if not refs or any(groups.get(f"{pair.split}/{source}") != height for source in pair.sources):
                return image, {"status": "skipped", "reason": "no verified same-altitude references"}
            average, deviation = dataset.color_statistics(refs)
            result = color.transfer(unit, average, deviation, p["blend"])
            extra = {"references": refs, "height_group": height}
        elif name == "YIQAugmentation":
            result = color.augment(unit, **p)
        elif name == "ColorReduction":
            result = color.reduce_color(unit, p["mode"])
        elif name == "ColorRestoration":
            if not dataset.color_reference_ids:
                return image, {"status": "skipped", "reason": "no RGB training references"}
            result = color.restore(unit, dataset.restoration_table(), p["smoothing"])
            extra = {"references": dataset.color_reference_ids}
        elif name == "GradientSharpen":
            def operation(luminance):
                return filters.sharpen(luminance, **p)

            result = color.luminance_filter(unit, operation) if mode == "rgb" else operation(unit)
        else:
            raise ValueError(f"Неизвестное фотометрическое преобразование «{name}».")
        result = result * limit
    return np.clip(result, 0, limit).astype(np.float32), extra


@dataclass
class PipelineResult:
    pair: object
    attempts: list
    dropped_at_import: dict


class DensityExceeded(ValueError):
    def __init__(self, attempts):
        super().__init__("Ни одна попытка обработки не уложилась в допустимое исходное число объектов на кадр.")
        self.attempts = attempts


def run_pipeline(pair, config, dataset, ordinal=0, dropped_at_import=None, cancelled=lambda: False):
    steps = config["steps"] if config["profile"] == "custom" else full_plan(config, pair, ordinal, dataset)
    validation = {"visibility": config["visibility"], "min_side": config["min_side"]}
    attempts = []
    for attempt in range(int(config["max_attempts"])):
        current = pair
        records = []
        for index, step in enumerate(steps):
            if cancelled():
                raise InterruptedError("Операция отменена.")
            item = ALGORITHMS[step["name"]]
            modes = item.modalities if step.get("modality", "all") == "all" else (step["modality"],)
            for mode in modes if item.kind == "photo" else ("pair",):
                seed = make_seed(config["seed"], pair.split, pair.pair_id, ordinal, index, mode, attempt)
                rng = np.random.default_rng(seed)
                record = {"name": item.name, "modality": mode, "seed": seed, "status": "applied"}
                records.append(record)
                if rng.random() >= step.get("probability", 1):
                    record.update(status="skipped", reason="probability")
                    continue
                supplied = step.get("parameters", {})
                sample = step.get("sample", False)
                if sample and item.name == "AlphaPatchMix" and "border" not in supplied:
                    supplied = supplied | {"border": item.parameters["border"].default}
                if sample and item.name == "Mosaic":
                    supplied = {key: value.default for key, value in item.parameters.items()} | supplied
                p = item.resolve(supplied, rng, sample)
                if step.get("sample") and item.name == "Rotate" and "angle" not in step.get("parameters", {}):
                    p["angle"] = float(rng.choice((90, 180, 270))) if rng.random() < 0.75 else float(rng.uniform(-15, 15))
                record["parameters"] = p
                if item.kind == "photo":
                    image, metadata = photometry(item.name, current.images[mode], mode, current.limits[mode],
                                                 p, rng, dataset, current)
                    current = replace(current, images=current.images | {mode: image})
                    record.update(metadata)
                elif item.kind == "geometry":
                    record["input_boxes"] = {key: len(rows) for key, rows in current.labels.items()}
                    current, metadata = spatial.spatial(current, item.name, p, **validation)
                    record.update(metadata)
                elif item.kind == "composition":
                    count = item.describe()["additional_pairs"]
                    choices = [candidate for candidate in dataset.ids(pair.split) if candidate not in current.sources]
                    if len(choices) < count:
                        record.update(status="skipped", reason="insufficient distinct source pairs")
                        continue
                    ids = rng.choice(choices, size=count, replace=False)
                    donors = [dataset.donor(pair.split, str(candidate)) for candidate in ids]
                    record["input_boxes"] = {key: sum(len(src.labels[key]) for src in [current, *donors])
                                             for key in MODALITIES}
                    if item.name == "Mosaic":
                        current, metadata = composition.mosaic([current, *donors], rng, **p, **validation)
                    else:
                        current, metadata = composition.patch_mix(current, donors[0], rng, **p, **validation)
                    record.update(metadata)
                if item.kind == "density" or (item.kind in {"geometry", "composition"} and record["status"] == "applied"):
                    maxima = dataset.density(cancelled)
                    counts = {key: len(current.labels[key]) for key in MODALITIES}
                    density_record = record if item.kind == "density" else {
                        "name": "DensityLimit", "modality": "pair", "status": "applied"}
                    density_record.update(limits=maxima, counts=counts)
                    if item.kind != "density":
                        records.append(density_record)
                    if any(counts[key] > maxima[key] for key in MODALITIES):
                        density_record["status"] = "rejected"
                        break
            if records[-1]["status"] == "rejected":
                break
        attempts.append(records)
        if not records or records[-1]["status"] != "rejected":
            output_id = f"{pair.pair_id}__{ordinal:03d}"
            return PipelineResult(replace(current, pair_id=output_id), attempts, dropped_at_import or {})
    raise DensityExceeded(attempts)
