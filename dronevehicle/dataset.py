from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .domain import Annotation, FramePair, MODALITIES, ROOT, rectangle
from .geometry import shift, transform_labels


ALIASES = {"feright_car": "freight_car", "feright": "freight_car",
           "freightcar": "freight_car", "truvk": "truck"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


@dataclass(frozen=True)
class Entry:
    images: dict[str, Path]
    labels: dict[str, Path]


def files_by_stem(directory, extensions):
    results = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            if path.suffix.lower() not in extensions or not entry.is_file():
                continue
            if path.stem in results:
                raise ValueError(f"Повторяющийся идентификатор «{path.stem}» в папке «{directory}».")
            info = entry.stat()
            results[path.stem] = path, info.st_size, info.st_mtime_ns
    return results


def optional_flag(obj, field):
    value = obj.findtext(field)
    if value is None:
        return None
    if value.strip().lower() in {"1", "true", "yes"}:
        return True
    if value.strip().lower() in {"0", "false", "no"}:
        return False
    return None


def read_xml(path, pair_id, modality, classes, current_max=None):
    root = ET.parse(path).getroot()
    if root.tag != "annotation":
        raise ValueError(f"Ожидался файл разметки «{path}» с корневым элементом annotation.")
    size = int(root.findtext("size/width", "0")), int(root.findtext("size/height", "0"))
    labels, dropped = [], Counter()
    objects = root.findall("object")
    if current_max is not None and len(objects) <= current_max:
        return size, (), dropped
    for index, obj in enumerate(objects):
        name = "_".join(obj.findtext("name", "").strip().lower().replace("-", " ").split())
        name = ALIASES.get(name, name)
        if name not in classes:
            dropped[f"unknown_class:{name}"] += 1
            continue
        polygon, box = obj.find("polygon"), obj.find("bndbox")
        try:
            if polygon is not None:
                points = np.array([(float(polygon.findtext(f"x{i}")), float(polygon.findtext(f"y{i}")))
                                   for i in range(1, 5)], dtype=np.float64)
            elif box is not None:
                coords = [float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
                if coords[0] >= coords[2] or coords[1] >= coords[3]:
                    dropped["degenerate"] += 1
                    continue
                points = rectangle(*coords)
            else:
                dropped["degenerate"] += 1
                continue
        except (TypeError, ValueError):
            dropped["invalid_coordinates"] += 1
            continue
        confidence = obj.findtext("confidence")
        try:
            confidence = float(confidence) if confidence is not None else None
        except ValueError:
            confidence = None
        labels.append(Annotation(
            object_id=f"{pair_id}/{modality}/{index}", pair_id=pair_id, modality=modality,
            name=name, polygon=points, occluded=optional_flag(obj, "occluded"),
            truncated=optional_flag(obj, "truncated"), track_id=obj.findtext("track_id"),
            confidence=confidence if confidence is None or np.isfinite(confidence) else None,
            source_attributes={child.tag: child.text.strip() for child in obj
                               if len(child) == 0 and child.text is not None},
        ))
    return size, tuple(labels), dropped


class Dataset:
    def __init__(self, path=ROOT / "config" / "dataset.json", splits=None):
        self.path = Path(path).resolve()
        self.config = json.loads(self.path.read_text(encoding="utf-8"))
        self.root = (self.path.parent / self.config["root"]).resolve()
        self.classes = tuple(line.strip() for line in (self.path.parent / "classes.txt")
                             .read_text(encoding="utf-8").splitlines() if line.strip())
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("В classes.txt должен быть непустой список уникальных имён классов.")
        self.border = int(self.config["white_border"])
        self.coordinates = self.config["annotation_coordinates"]
        if self.border < 0 or self.coordinates not in {"padded", "cropped"}:
            raise ValueError("Проверьте параметры white_border и annotation_coordinates в профиле импорта.")
        self.index, self.missing = {}, {}
        self._split_signatures = {}
        self.training_label_signature = None
        self._stats = {}
        self._restoration_table = None
        self._density = None
        for split, folders in self.config["splits"].items():
            if splits is not None and split not in splits:
                continue
            paths = {key: self.root / value for key, value in folders.items()}
            if not all(directory.is_dir() for directory in paths.values()):
                self.missing[split] = {"folders": [str(p) for p in paths.values() if not p.is_dir()]}
                continue
            files = {key: files_by_stem(directory, IMAGE_EXTENSIONS if key in MODALITIES else {".xml"})
                     for key, directory in paths.items()}
            ids = set.union(*(set(entries) for entries in files.values()))
            complete = set.intersection(*(set(entries) for entries in files.values()))
            self.missing[split] = {key: sorted(ids - entries.keys()) for key, entries in files.items()}
            signature = hashlib.sha256()
            label_signature = hashlib.sha256(repr((self.border, self.coordinates, self.classes)).encode())
            indexed = self.index[split] = {}
            for pair_id in sorted(complete):
                indexed[pair_id] = Entry({mode: files[mode][pair_id][0] for mode in MODALITIES},
                                         {mode: files[mode + "_labels"][pair_id][0] for mode in MODALITIES})
                for key, entries in files.items():
                    path, size, modified = entries[pair_id]
                    stamp = f"{key}:{path.relative_to(self.root)}:{size}:{modified}\n".encode()
                    signature.update(stamp)
                    if split == "train" and key.endswith("_labels"):
                        label_signature.update(stamp)
            self._split_signatures[split] = signature.hexdigest()
            if split == "train":
                for module in (Path(__file__), Path(__file__).with_name("geometry.py")):
                    label_signature.update(module.read_bytes())
                self.training_label_signature = label_signature.hexdigest()

    def ids(self, split):
        return tuple(self.index.get(split, {}))

    def fingerprint(self, splits, config=None):
        digest = hashlib.sha256(json.dumps(self.config if config is None else config, sort_keys=True).encode())
        digest.update(repr(self.classes).encode())
        for split in sorted(set(splits)):
            digest.update(f"{split}:{self._split_signatures.get(split, '')}\n".encode())
        return digest.hexdigest()

    def _labels(self, split, pair_id, mode, size=None, current_max=None):
        path = self.index[split][pair_id].labels[mode]
        source_size, objects, dropped = read_xml(path, f"{split}/{pair_id}", mode, self.classes, current_max)
        padded_width, padded_height = source_size
        if self.coordinates == "cropped":
            padded_width += self.border * 2
            padded_height += self.border * 2
        if size is not None and (padded_width, padded_height) != size:
            raise ValueError(f"Размеры в разметке «{path}» не совпадают с размерами изображения.")
        width, height = padded_width - self.border * 2, padded_height - self.border * 2
        if min(width, height) <= 0:
            raise ValueError(f"В разметке «{path}» указаны недопустимые размеры изображения.")
        offset = -self.border if self.coordinates == "padded" else 0
        result, clipped = transform_labels(objects, shift(offset, offset), (0, 0, width, height))
        dropped.update(clipped)
        return result, dropped

    def load(self, split, pair_id):
        return self.load_with_report(split, pair_id)[0]

    def load_with_report(self, split, pair_id):
        try:
            entry = self.index[split][pair_id]
        except KeyError as exc:
            raise ValueError(f"Не найдена полная пара RGB и ИК «{split}/{pair_id}».") from exc
        images, labels, limits, dropped = {}, {}, {}, {}
        source_size = None
        for mode, path in entry.images.items():
            with Image.open(path) as image:
                image_format = image.format
                if source_size is not None and source_size != image.size:
                    raise ValueError(f"Размеры изображений RGB и ИК в паре «{split}/{pair_id}» различаются.")
                source_size = width, height = image.size
                labels[mode], dropped[mode] = self._labels(split, pair_id, mode, image.size)
                if self.border:
                    image = image.crop((self.border, self.border, width - self.border, height - self.border))
                if mode == "rgb":
                    data = np.asarray(image.convert("RGB"))
                else:
                    data = np.asarray(image)
                    if data.ndim == 3:
                        if np.array_equal(data[..., 0], data[..., 1]) and np.array_equal(data[..., 0], data[..., 2]):
                            data = data[..., 0]
                        else:
                            data = np.asarray(image.convert("L"))
                    if data.dtype == np.int32 and image.mode == "I" and image_format == "PNG":
                        data = data.astype(np.uint16)
                limits[mode] = float(np.iinfo(data.dtype).max)
                images[mode] = data.astype(np.float32)
        return FramePair(pair_id, split, images, labels, limits, (pair_id,)), dropped

    @lru_cache(maxsize=12)
    def donor(self, split, pair_id):
        return self.load(split, pair_id)

    def density(self, cancelled=lambda: False):
        if self._density is None:
            ids = self.ids("train")
            if not ids:
                raise ValueError("Для контроля плотности нужны полные пары из обучающего раздела train.")
            verified = self.config.get("verified_density", {})
            if verified.get("training_label_sha256") == self.training_label_signature:
                counts = verified["counts"]
                if all(type(counts.get(mode)) is int and counts[mode] >= 0 for mode in MODALITIES):
                    self._density = {mode: counts[mode] for mode in MODALITIES}
                    return self._density
            maxima = dict.fromkeys(MODALITIES, 0)
            for pair_id in ids:
                if cancelled():
                    raise InterruptedError("Операция отменена.")
                for mode in MODALITIES:
                    labels, _ = self._labels("train", pair_id, mode, current_max=maxima[mode])
                    maxima[mode] = max(maxima[mode], len(labels))
            self._density = maxima
        return self._density

    @property
    def color_reference_ids(self):
        selected = self.config.get("color_references", [])
        if selected:
            return tuple(dict.fromkeys(selected))
        return self.ids("train")[:1]

    def references_for_height(self, split, pair_id):
        groups = self.config.get("height_groups", {})
        height = groups.get(f"{split}/{pair_id}")
        if height is None:
            return ()
        return tuple(candidate for candidate in self.ids("train")
                     if (split != "train" or pair_id != candidate)
                     and groups.get(f"train/{candidate}") == height)

    def color_statistics(self, references):
        if references not in self._stats:
            total = np.zeros(3)
            squares = np.zeros(3)
            count = 0
            for pair_id in references:
                pair = self.donor("train", pair_id)
                pixels = (pair.images["rgb"] / pair.limits["rgb"]).reshape(-1, 3)
                total += pixels.sum(axis=0, dtype=np.float64)
                squares += np.einsum("ij,ij->j", pixels, pixels, dtype=np.float64)
                count += len(pixels)
            mean = total / count
            self._stats[references] = mean, np.sqrt(np.maximum(squares / count - mean**2, 0))
        return self._stats[references]

    def restoration_table(self):
        from .augmentations.color import restoration_index

        if self._restoration_table is None:
            def images():
                for pair_id in self.color_reference_ids:
                    pair = self.donor("train", pair_id)
                    yield pair.images["rgb"] / pair.limits["rgb"]

            self._restoration_table = restoration_index(images())
        return self._restoration_table
