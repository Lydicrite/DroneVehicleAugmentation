from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import json
import logging
import os
import shutil

import numpy as np

from .domain import MODALITIES
from .export import read_pair_annotations, sha
from .jobs import batch, locked_run, manifest_rows, write_json
from .messages import PROFILES, error_message


THRESHOLDS = np.linspace(0.5, 0.95, 10)
SIZE_GROUPS = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, np.inf)}


def iou(box, candidates):
    mins = np.maximum(candidates[:, :2], box[:2])
    maxs = np.minimum(candidates[:, 2:], box[2:])
    intersection = np.prod(np.maximum(maxs - mins, 0), axis=1)
    area = np.prod(candidates[:, 2:] - candidates[:, :2], axis=1)
    union = np.prod(box[2:] - box[:2]) + area - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0)


def matches(predictions, targets, thresholds=THRESHOLDS):
    ordered = sorted(predictions, key=lambda row: -row[1])
    found = np.zeros((len(ordered), len(thresholds)), dtype=bool)
    matched = defaultdict(set)
    for row, (image, _, box) in enumerate(ordered):
        candidates = targets.get(image)
        if candidates is None or not len(candidates):
            continue
        overlaps = iou(np.asarray(box), candidates)
        ranked = np.flatnonzero(overlaps >= thresholds[0])
        ranked = ranked[np.argsort(-overlaps[ranked], kind="stable")]
        for column, threshold in enumerate(thresholds):
            used = matched[image, column]
            for index in ranked:
                if overlaps[index] < threshold:
                    break
                if index not in used:
                    used.add(index)
                    found[row, column] = True
                    break
    return found, matched


def metrics(predictions, labels, classes, confidence):
    target_rows = defaultdict(lambda: defaultdict(list))
    for image, annotations in labels.items():
        for name, box in annotations:
            target_rows[name][image].append(box)
    by_class = defaultdict(list)
    for image, name, score, box in predictions:
        by_class[name].append((image, score, box))
    ap, recall = {}, {}
    size_counts, size_found = defaultdict(int), defaultdict(int)
    for name in classes:
        targets = {image: np.asarray(boxes) for image, boxes in target_rows[name].items()}
        count = sum(map(len, targets.values()))
        ranked = by_class[name]
        if count:
            hits, _ = matches(ranked, targets)
            cumulative = np.cumsum(hits, axis=0)
            precision = cumulative / np.arange(1, len(hits) + 1)[:, None]
            envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            values = []
            for col in range(len(THRESHOLDS)):
                recall_levels = cumulative[:, col] / count
                indices = np.searchsorted(recall_levels, np.linspace(0, 1, 101), side="left")
                values.append(float(np.r_[envelope[:, col], 0][indices].mean()))
            ap[name] = values
        filtered = [row for row in ranked if row[1] >= confidence]
        hits, matched = matches(filtered, targets, [0.5])
        recall[name] = {"objects": count, "recall": float(hits.sum() / count) if count else None,
                        "ap50": ap[name][0] if count else None,
                        "ap50_95": float(np.mean(ap[name])) if count else None}
        for image, boxes in targets.items():
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            used = list(matched[image, 0])
            for group, (low, high) in SIZE_GROUPS.items():
                mask = (areas >= low) & (areas < high)
                size_counts[group] += int(mask.sum())
                size_found[group] += int(mask[used].sum()) if used else 0
    return {
        "mAP@0.5": float(np.mean([values[0] for values in ap.values()])) if ap else None,
        "mAP@0.5:0.95": float(np.mean(list(ap.values()))) if ap else None,
        "classes": recall,
        "size_groups": {key: {"objects": size_counts[key], "recall": size_found[key] / size_counts[key]
                              if size_counts[key] else None} for key in SIZE_GROUPS},
    }


def score_difference(first, second):
    differences = {}
    for key, value in first.items():
        if isinstance(value, dict):
            differences.update({f"{key}/{child}": gap for child, gap in score_difference(value, second[key]).items()})
        elif value is not None and second[key] is not None and key != "objects":
            differences[key] = abs(value - second[key])
    return differences


def choose_confidence(predictions, labels, classes):
    grouped = {name: defaultdict(list) for name in classes}
    for image, rows in labels.items():
        for name, box in rows:
            grouped[name][image].append(box)
    count = sum(len(rows) for name in classes for rows in grouped[name].values())
    scores = []
    for confidence in (0.05, 0.10, 0.20, 0.25, 0.35, 0.5):
        selected = [(image, name, score, box) for image, name, score, box in predictions if score >= confidence]
        hits = 0
        for name in classes:
            candidates = [(image, score, box) for image, cls, score, box in selected if cls == name]
            targets = {image: np.asarray(rows) for image, rows in grouped[name].items()}
            found, _ = matches(candidates, targets, [0.5])
            hits += int(found.sum())
        scores.append((2 * hits / max(1, len(selected) + count), confidence))
    return max(scores)[1]


def link_dataset(root, train_run, val_run, train_ids, val_ids, mode, classes):
    for split, run, ids in (("train", train_run, train_ids), ("val", val_run, val_ids)):
        for folder, ext in (("images", "png"), ("labels", "txt")):
            target = root / folder / split
            target.mkdir(parents=True, exist_ok=True)
            for pair_id in ids:
                name = f"{pair_id}__000.{ext}"
                destination = target / name
                source = run / split / f"{folder}_{mode}" / name
                if not destination.exists():
                    try:
                        os.link(source, destination)
                    except OSError:
                        shutil.copy2(source, destination)
    # Формат YAML для описания выборки допускает синтаксис JSON.
    config = root / "data.yaml"
    write_json(config, {"path": root.as_posix(), "train": "images/train", "val": "images/val",
                        "names": list(classes), "channels": 3})
    return config


def references(run, split, ids, mode, classes):
    canonical, imported = {}, {}
    for pair_id in ids:
        output = f"{pair_id}__000"
        rows = read_pair_annotations(run, split, output, classes)[mode]
        canonical[output] = []
        imported[output] = []
        for row in rows:
            points = np.asarray(row["polygon"])
            canonical[output].append((row["name"], [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]))
            imported[output].append((row["name"], row["box"]))
    return canonical, imported


def predictions(model, run, split, ids, mode, classes, imgsz, device, max_det):
    paths = [str(run / split / f"images_{mode}" / f"{pair_id}__000.png") for pair_id in ids]
    rows = []
    for start in range(0, len(paths), 8):
        for item in model.predict(paths[start:start + 8], imgsz=imgsz, device=device, conf=0.001,
                                  max_det=max_det, stream=True, verbose=False, save=False):
            image = Path(item.path).stem
            for x1, y1, x2, y2, score, cls in item.boxes.data.cpu().numpy():
                rows.append((image, classes[int(cls)], float(score), [float(v) for v in (x1, y1, x2, y2)]))
    return rows


@contextmanager
def quiet_detector():
    """Отключает служебный вывод Ultralytics на время вызова детектора."""
    logger = logging.getLogger("ultralytics")
    previous_level, was_disabled = logger.level, logger.disabled
    logger.setLevel(logging.CRITICAL + 1)
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = was_disabled
        logger.setLevel(previous_level)


def evaluate(dataset, config, out, weights, *, epochs, imgsz, batch_size, device, max_det,
             train_limit=None, val_limit=None, test_limit=None, progress=lambda message: None):
    out, weights = Path(out).resolve(), Path(weights).resolve()
    if not weights.is_file():
        raise ValueError(f"Файл весов детектора «{weights}» не найден.")
    if out.is_relative_to(dataset.root) or dataset.root.is_relative_to(out):
        raise ValueError("Для результатов оценки выберите отдельную папку вне исходного набора данных.")
    if min(epochs, imgsz, batch_size, max_det) < 1:
        raise ValueError("Число эпох, размер изображения, размер пакета и лимит обнаружений должны быть положительными.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "ultralytics_config"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib_config"))
    with quiet_detector():
        from ultralytics import YOLO, __version__

    def select(split, count):
        ids = dataset.ids(split)
        if count is not None and not 1 <= count:
            raise ValueError(f"Лимит пар для раздела «{split}» должен быть положительным.")
        if not ids:
            raise ValueError(f"Для оценки нужны пары с разметкой в разделе «{split}».")
        if count is None or count >= len(ids):
            return ids
        return tuple(ids[index] for index in np.linspace(0, len(ids) - 1, count, dtype=int))

    profiles = ("baseline", "geometry", "full")
    splits = {split: select(split, limit) for split, limit in
              (("train", train_limit), ("val", val_limit), ("test", test_limit))}
    settings = {"weights_sha256": sha(weights), "epochs": epochs, "imgsz": imgsz,
                "batch_size": batch_size, "device": device, "max_det": max_det,
                "seed": config["seed"], "ultralytics": __version__, "confidence_iou": 0.5,
                "metric_tolerance": 0.005, "splits": {key: list(ids) for key, ids in splits.items()},
                "pipeline": config}
    with locked_run(out):
        settings_file = out / "settings.json"
        if settings_file.exists() and json.loads(settings_file.read_text(encoding="utf-8")) != settings:
            raise ValueError("Параметры оценки изменились. Выберите новую папку результатов.")
        write_json(settings_file, settings)
        batches = {name: out / "exports" / name for name in (*profiles, "val", "test")}
        for name, path in batches.items():
            split = name if name in {"val", "test"} else "train"
            profile = "baseline" if name in {"val", "test"} else name
            progress(f"Подготовка выборки «{PROFILES[name]}». Пар: {len(splits[split])}.")
            batch(dataset, config | {"profile": profile}, split, path, selected_ids=splits[split])
        completed = {name: {row["input"]: row for row in manifest_rows(path)
                            if row["status"] == "completed"} for name, path in batches.items()}
        train_ids = tuple(pair_id for pair_id in splits["train"]
                          if all(pair_id in completed[name] for name in profiles))
        val_ids = tuple(pair_id for pair_id in splits["val"] if pair_id in completed["val"])
        test_ids = tuple(pair_id for pair_id in splits["test"] if pair_id in completed["test"])
        if not (train_ids and val_ids and test_ids):
            raise ValueError("Невозможно сравнить профили: общая обучающая, валидационная или тестовая выборка пуста.")
        report = {"settings": settings, "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
                  "used_ids": {"train": train_ids, "val": val_ids, "test": test_ids}, "results": {}}
        for mode in MODALITIES:
            val_targets, _ = references(batches["val"], "val", val_ids, mode, dataset.classes)
            canonical, imported = references(batches["test"], "test", test_ids, mode, dataset.classes)
            confidence = None
            results = report["results"][mode] = {}
            for profile in profiles:
                title = f"{'RGB' if mode == 'rgb' else 'ИК'} · {PROFILES[profile]}"
                progress(f"Обучение детектора · {title}")
                directory = out / "models" / mode / profile
                data = link_dataset(directory / "data", batches[profile], batches["val"],
                                    train_ids, val_ids, mode, dataset.classes)
                try:
                    with quiet_detector():
                        model = YOLO(str(weights))
                        model.add_callback("on_train_epoch_end", lambda trainer:
                                           progress(f"{title} · эпоха {trainer.epoch + 1}/{epochs} завершена"))
                        model.train(data=str(data), project=str(directory), name="train", exist_ok=True,
                                    epochs=epochs, imgsz=imgsz, batch=batch_size, device=device, workers=0,
                                    seed=config["seed"], deterministic=True, patience=0, amp=False, plots=False,
                                    mosaic=0, mixup=0, cutmix=0, copy_paste=0, hsv_h=0, hsv_s=0, hsv_v=0,
                                    translate=0, degrees=0, scale=0, shear=0, perspective=0, flipud=0, fliplr=0,
                                    bgr=0, close_mosaic=0, max_det=max_det, verbose=False)
                        model = YOLO(str(Path(model.trainer.save_dir) / "weights" / "last.pt"))
                        if confidence is None:
                            val_output = predictions(model, batches["val"], "val", val_ids, mode, dataset.classes,
                                                     imgsz, device, max_det)
                            confidence = choose_confidence(val_output, val_targets, dataset.classes)
                        detected = predictions(model, batches["test"], "test", test_ids, mode, dataset.classes,
                                               imgsz, device, max_det)
                except Exception as exc:
                    raise ValueError(f"Ошибка детектора · {title}. {error_message(exc)}") from exc
                write_json(directory / "test_predictions.json", detected)
                first = metrics(detected, canonical, dataset.classes, confidence)
                second = metrics(detected, imported, dataset.classes, confidence)
                difference = score_difference(first, second)
                changed = sum(completed[profile][pair_id]["pixel_sha256"][mode]
                              != completed["baseline"][pair_id]["pixel_sha256"][mode] for pair_id in train_ids)
                results[profile] = {
                    "confidence": confidence, "canonical": first, "reimported": second,
                    "metric_differences": difference, "roundtrip_passed": max(difference.values(), default=0) <= 0.005,
                    "changed_training_fraction": changed / len(train_ids),
                    "train_boxes": sum(completed[profile][item]["output_boxes"][mode] for item in train_ids),
                }
                write_json(out / "metrics.json", report)
        return report
