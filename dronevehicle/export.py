import hashlib
import json

import numpy as np
from PIL import Image

from .domain import MODALITIES


def serialize(labels, size, classes):
    width, height = size
    names = {name: index for index, name in enumerate(classes)}
    lines = []
    for label in labels:
        x1, y1, x2, y2 = label.box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Недопустимые координаты рамки объекта «{label.object_id}» ({label.box}).")
        values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                  (x2 - x1) / width, (y2 - y1) / height)
        lines.append(" ".join((str(names[label.name]), *(f"{value:.6f}" for value in values))) + "\n")
    return "".join(lines)


def deserialize(text, size, classes):
    width, height = size
    rows = []
    for line in text.splitlines():
        class_id, *coordinates = line.split()
        class_id = int(class_id)
        if not 0 <= class_id < len(classes):
            raise ValueError("Недопустимый идентификатор класса YOLO.")
        cx, cy, w, h = map(float, coordinates)
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError("Недопустимые нормализованные координаты YOLO.")
        box = ((cx - w / 2) * width, (cy - h / 2) * height,
               (cx + w / 2) * width, (cy + h / 2) * height)
        if (box[0] < -width * 0.000000751 or box[2] > width * 1.000000751
                or box[1] < -height * 0.000000751 or box[3] > height * 1.000000751):
            raise ValueError("После денормализации рамка выходит за границы кадра сильнее допустимого округления.")
        rows.append((classes[class_id], box))
    return rows


def pixel_array(pair, mode):
    limit = pair.limits[mode]
    dtype = np.uint8 if limit <= 255 else np.uint16
    return np.rint(np.clip(pair.images[mode], 0, limit)).astype(dtype)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_sha(array):
    digest = hashlib.sha256(f"{array.shape}:{array.dtype}:".encode())
    digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def write_pair(pair, target, classes):
    width, height = pair.size
    created, errors, hashes = [], {}, {}
    metadata = {"schema_version": 1, "pair_id": pair.pair_id, "width": width, "height": height,
                "sources": pair.sources, "modalities": {}}
    for mode in MODALITIES:
        image_path = target / pair.split / f"images_{mode}" / f"{pair.pair_id}.png"
        text_path = target / pair.split / f"labels_{mode}" / f"{pair.pair_id}.txt"
        for path in (image_path, text_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            created.append(path)
        image = pixel_array(pair, mode)
        Image.fromarray(image).save(image_path, compress_level=1)
        text_path.write_text(serialize(pair.labels[mode], pair.size, classes), encoding="utf-8", newline="\n")
        with Image.open(image_path) as saved:
            written = np.asarray(saved)
            if saved.size != pair.size or not np.array_equal(written, image):
                raise ValueError(f"Изображение «{image_path}» изменилось при сохранении и повторном чтении.")
            hashes[mode] = pixel_sha(written.astype(image.dtype, copy=False))
            parsed = deserialize(text_path.read_text(encoding="utf-8"), saved.size, classes)
        if len(parsed) != len(pair.labels[mode]):
            raise ValueError("После повторного чтения файла YOLO изменилось число рамок.")
        mode_errors, attributes = [], []
        boundary_rounding = 0
        for row, (source, (name, box)) in enumerate(zip(pair.labels[mode], parsed)):
            deltas = np.abs(np.asarray(source.box) - box)
            if source.name != name or deltas.max() > 0.5:
                raise ValueError(f"После повторного чтения YOLO разметка объекта «{source.object_id}» изменилась.")
            mode_errors.extend(deltas.tolist())
            boundary_rounding += int(box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height)
            attributes.append({"row_index": row, "object_id": source.object_id,
                               "source_pair_id": source.pair_id, "occluded": source.occluded,
                               "truncated": source.truncated, "track_id": source.track_id,
                               "confidence": source.confidence, "polygon": source.polygon.tolist(),
                               "source_attributes": source.source_attributes})
        errors[mode] = {"coordinates": mode_errors, "boundary_rounding": boundary_rounding}
        metadata["modalities"][mode] = {"sha256": sha(text_path), "objects": attributes}
    meta = target / pair.split / "annotation_meta" / f"{pair.pair_id}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    created.append(meta)
    return created, errors, hashes


def read_pair_annotations(run, split, pair_id, classes):
    directory = run / split
    metadata = json.loads((directory / "annotation_meta" / f"{pair_id}.json").read_text(encoding="utf-8"))
    if metadata["pair_id"] != pair_id or metadata["schema_version"] != 1:
        raise ValueError("Неизвестная версия или неверный идентификатор пары в дополнительных данных разметки.")
    restored = {}
    for mode in MODALITIES:
        path = directory / f"labels_{mode}" / f"{pair_id}.txt"
        mode_data = metadata["modalities"][mode]
        if sha(path) != mode_data["sha256"]:
            raise ValueError(f"Контрольная сумма разметки «{path}» не совпадает с сохранённой.")
        rows = deserialize(path.read_text(encoding="utf-8"), (metadata["width"], metadata["height"]), classes)
        attributes = mode_data["objects"]
        if len(rows) != len(attributes) or any(row["row_index"] != i for i, row in enumerate(attributes)):
            raise ValueError("Строки разметки TXT не соответствуют дополнительным данным.")
        restored[mode] = [dict(attrs, name=name, box=box)
                          for attrs, (name, box) in zip(attributes, rows)]
    return restored
