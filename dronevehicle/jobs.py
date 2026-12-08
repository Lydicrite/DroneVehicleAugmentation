from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import PIL
from PIL import Image

from . import __version__
from .domain import MODALITIES, ROOT
from .export import pixel_array, pixel_sha, serialize, sha, write_pair
from .messages import error_message
from .pipeline import DensityExceeded, run_pipeline, validate_config


PIPELINE_FILES = ("__init__.py", "dataset.py", "domain.py", "export.py", "geometry.py", "pipeline.py")
# До русификации использовались две подписи исходников. Принимаем их только
# для проверенной редакции конвейера и при совпадении остальных данных запуска.
LEGACY_V1_HASH = "79b8817a9c0c2b20c0d17878ac36c93951024236940346f01d209e89b1ee7805"
LEGACY_V1_PIPELINE = "43c0e569add368a78493c8ef08c578433a72ed35a3f897b782b19497e7e61fd1"
LOCALIZED_V1_PIPELINE = "9402ea80237af31c54f2071c461cb5ed688b67bdb961c7e9bb1422bad9903995"


def noop(*args):
    pass


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


@contextmanager
def locked_run(directory, lock_name=".lock"):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / lock_name).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Другой процесс выполняет запись в папку «{directory}».") from exc
        yield


def version_info():
    digest = hashlib.sha256()
    package = ROOT / "dronevehicle"
    sources = [package / name for name in PIPELINE_FILES]
    sources.extend((package / "augmentations").rglob("*.py"))
    for path in sorted(sources):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes())
    return {"application": __version__, "code_sha256": digest.hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__}


def describe_run(dataset, config, split):
    return {"schema_version": 1, "settings": config, "split": split, "versions": version_info(),
            "classes": list(dataset.classes), "dataset_config": str(dataset.path),
            "dataset_settings": dataset.config, "dataset_index_sha256": dataset.fingerprint((split, "train"))}


def matching_run(saved, current, dataset):
    if saved == current:
        return True
    versions = current["versions"]
    old_hash = saved.get("versions", {}).get("code_sha256")
    if (versions["application"] == "1.0.0" and versions["code_sha256"] == LOCALIZED_V1_PIPELINE
            and old_hash in (LEGACY_V1_HASH, LEGACY_V1_PIPELINE)):
        current = current | {"versions": versions | {"code_sha256": old_hash}}
    old_config = saved.get("dataset_settings", {})
    new_config = current["dataset_settings"]
    old_density, new_density = (config.get("verified_density", {}) for config in (old_config, new_config))
    if (old_density.get("counts") == new_density.get("counts")
            and old_density.get("training_label_sha256") != new_density.get("training_label_sha256")
            and (old_config | {"verified_density": new_density}) == new_config):
        # Подпись кеша меняется при переводе исходников. Сам индекс сверяем
        # заново по параметрам профиля, записанным при исходном запуске.
        index = dataset.fingerprint((current["split"], "train"), config=old_config)
        current = current | {"dataset_settings": old_config, "dataset_index_sha256": index}
    return saved == current


def manifest_rows(run, *, repair=False):
    path = run / "manifest.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("r+b" if repair else "rb") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if repair:
                    stream.truncate(position)
                break
            rows.append(json.loads(line))
    return rows


def publish_row(run, row):
    with (run / "manifest.jsonl").open("ab") as stream:
        stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def check_output(run, dataset):
    if run.is_relative_to(dataset.root) or dataset.root.is_relative_to(run):
        raise ValueError("Выберите отдельную папку результатов вне исходного набора данных.")


def prepare_run(run, dataset, config, split):
    check_output(run, dataset)
    metadata = describe_run(dataset, config, split)
    path = run / "run.json"
    if path.exists():
        if not matching_run(json.loads(path.read_text(encoding="utf-8")), metadata, dataset):
            raise ValueError(f"Для папки «{run}» изменились настройки, окружение или индекс датасета. "
                             "Выберите новую папку запуска.")
    else:
        if any(item.name not in {".lock", "run.json.tmp"} for item in run.iterdir()):
            raise ValueError(f"Папка «{run}» не пуста. Для нового запуска выберите пустую папку.")
        # Сохраняем настройки до первого кадра, чтобы прерванный запуск можно было продолжить.
        write_json(path, metadata)
    classes_file = run / "classes.txt"
    expected = "\n".join(dataset.classes) + "\n"
    if not classes_file.is_file() or classes_file.read_text(encoding="utf-8") != expected:
        temporary = classes_file.with_suffix(".txt.tmp")
        temporary.write_text(expected, encoding="utf-8", newline="\n")
        os.replace(temporary, classes_file)


def preview(dataset, config, split, pair_id, ordinal=0, cancelled=lambda: False):
    validate_config(config)
    original, dropped = dataset.load_with_report(split, pair_id)
    result = run_pipeline(original, config, dataset, ordinal, dropped, cancelled)
    return original, result


def finish_pair(run, original, result, dataset, ordinal):
    with TemporaryDirectory(prefix=".staging-", dir=run) as folder:
        staging = Path(folder)
        created, errors, hashes = write_pair(result.pair, staging, dataset.classes)
        files = {}
        for path in created:
            relative = path.relative_to(staging)
            files[relative.as_posix()] = sha(path)
            destination = run / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, destination)
    row = {"status": "completed", "input": original.pair_id, "ordinal": ordinal,
           "output": result.pair.pair_id, "sources": result.pair.sources, "files": files,
           "pixel_sha256": hashes, "attempts": result.attempts, "export_error": errors,
           "import_dropped": result.dropped_at_import,
           "input_boxes": {mode: len(original.labels[mode]) for mode in MODALITIES},
           "output_boxes": {mode: len(result.pair.labels[mode]) for mode in MODALITIES}}
    publish_row(run, row)
    return row


def save_preview(run, dataset, config, original, result, ordinal=0):
    run = Path(run).resolve()
    check_output(run, dataset)
    with locked_run(run):
        prepare_run(run, dataset, config, original.split)
        manifest_rows(run, repair=True)
        finish_pair(run, original, result, dataset, ordinal)
        report(run)


def report(run):
    rows = manifest_rows(run)
    last = {(row["input"], row["ordinal"]): row for row in rows}
    accepted = [row for row in last.values() if row["status"] == "completed"]
    total_errors = defaultdict(list)
    boundaries, input_boxes, output_boxes, import_dropped = Counter(), Counter(), Counter(), {}
    drop_by_step, inputs_by_step = {}, {}
    for row in accepted:
        input_boxes.update(row["input_boxes"])
        output_boxes.update(row["output_boxes"])
        for mode, value in row["export_error"].items():
            total_errors[mode].extend(value["coordinates"])
            boundaries[mode] += value["boundary_rounding"]
        for mode, reasons in row["import_dropped"].items():
            import_dropped.setdefault(mode, Counter()).update(reasons)
        for step in row["attempts"][-1]:
            if step["status"] != "applied":
                continue
            for mode, reasons in step.get("dropped", {}).items():
                key = f"{step['name']}/{mode}"
                drop_by_step.setdefault(key, Counter()).update(reasons)
                inputs_by_step[key] = inputs_by_step.get(key, 0) + step.get("input_boxes", {}).get(mode, 0)
    errors = {}
    for mode in MODALITIES:
        values = total_errors[mode]
        errors[mode] = {
            "max_px": max(values, default=0.0), "mean_px": float(np.mean(values)) if values else 0.0,
            "p95_px": float(np.percentile(values, 95)) if values else 0.0,
            "coordinates": len(values), "rounding_at_boundary": boundaries[mode],
        }
    summary = {"pairs": dict(Counter(row["status"] for row in last.values())),
               "input_boxes": input_boxes, "output_boxes": output_boxes, "import_dropped": import_dropped,
               "density_rejections": sum(step["status"] == "rejected" for row in last.values()
                                         for attempt in row.get("attempts", []) for step in attempt),
               "steps": {key: {"reasons": counts, "input_boxes": inputs_by_step[key],
                               "discard_fraction": (sum(counts.values()) / inputs_by_step[key]
                                                    if inputs_by_step[key] else 0)}
                         for key, counts in drop_by_step.items()}, "export_error": errors}
    write_json(run / "report.json", summary)
    return summary


def preflight(dataset, config, split):
    validate_config(config)
    ids = dataset.ids(split)
    if not ids:
        raise ValueError(f"В разделе «{split}» нет полных пар изображений и разметки.")
    if config["profile"] == "full":
        required = 4 if config["probabilities"]["Mosaic"] else 2 if config["probabilities"]["AlphaPatchMix"] else 1
    else:
        required = max((ALGORITHM_PAIRS.get(step["name"], 1) for step in config.get("steps", [])), default=1)
    if len(ids) < required:
        raise ValueError(f"Для этого профиля нужно не менее {required} разных пар в разделе «{split}».")
    if (config["profile"] == "full" or any(step["name"] == "ColorRestoration" for step in config.get("steps", []))):
        if not dataset.color_reference_ids or set(dataset.color_reference_ids) - set(dataset.ids("train")):
            raise ValueError("Проверьте RGB-эталоны для восстановления цветности в обучающем разделе.")
    return ids


ALGORITHM_PAIRS = {"Mosaic": 4, "AlphaPatchMix": 2}


def batch(dataset, config, split, run, outputs=1, limit=None, progress=noop, cancelled=lambda: False,
          selected_ids=None):
    from time import perf_counter

    started = perf_counter()
    available = preflight(dataset, config, split)
    if selected_ids is not None and set(selected_ids) - set(available):
        raise ValueError(f"В списке есть идентификаторы пар, которых нет в разделе «{split}».")
    ids = (available if selected_ids is None else selected_ids)[:limit]
    if outputs < 1 or not ids:
        raise ValueError("Выберите хотя бы одну пару и не менее одного результата на пару.")
    run = Path(run).resolve()
    check_output(run, dataset)
    total = len(ids) * outputs
    with locked_run(run):
        prepare_run(run, dataset, config, split)
        prior = {(row["input"], row["ordinal"]): row for row in manifest_rows(run, repair=True)}
        stopped = False
        for index, (pair_id, ordinal) in enumerate(((p, n) for p in ids for n in range(outputs)), 1):
            if cancelled():
                break
            old = prior.get((pair_id, ordinal))
            if old and old["status"] == "completed" and all(
                (run / path).is_file() and sha(run / path) == digest for path, digest in old["files"].items()
            ):
                progress(index, total, f"Пара {pair_id} уже сохранена.")
                continue
            try:
                original, dropped = dataset.load_with_report(split, pair_id)
                result = run_pipeline(original, config, dataset, ordinal, dropped, cancelled)
            except InterruptedError:
                stopped = True
                break
            except DensityExceeded as exc:
                publish_row(run, {"input": pair_id, "ordinal": ordinal, "status": "rejected",
                                  "reason": str(exc), "attempts": exc.attempts})
                progress(index, total, f"Пара {pair_id} отклонена. {exc}")
            except (ValueError, KeyError, OSError, SyntaxError) as exc:
                message = error_message(exc)
                publish_row(run, {"input": pair_id, "ordinal": ordinal, "status": "error", "reason": message})
                progress(index, total, f"Ошибка обработки пары {pair_id}. {message}")
            else:
                finish_pair(run, original, result, dataset, ordinal)
                progress(index, total, f"Сохранён результат {result.pair.pair_id} для пары {pair_id}.")
        summary = report(run)
        summary.update(cancelled=stopped or cancelled(), elapsed_seconds=perf_counter() - started)
        write_json(run / "report.json", summary)
        return summary


def replay(dataset, run, output_id):
    run = Path(run).resolve()
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    split, config = metadata["split"], metadata["settings"]
    if not matching_run(metadata, describe_run(dataset, config, split), dataset):
        raise ValueError("Настройки запуска, индекс датасета или версии ПО не совпадают с сохранёнными.")
    row = next((row for row in reversed(manifest_rows(run)) if row.get("output") == output_id), None)
    if row is None:
        raise ValueError(f"Сохранённый результат «{output_id}» не найден.")
    _, repeated = preview(dataset, config, split, row["input"], row["ordinal"])
    result = {}
    for mode in MODALITIES:
        label_file = run / split / f"labels_{mode}" / f"{output_id}.txt"
        image_file = run / split / f"images_{mode}" / f"{output_id}.png"
        image = pixel_array(repeated.pair, mode)
        with Image.open(image_file) as saved:
            same_image = np.array_equal(image, np.asarray(saved))
        result[mode] = {
            "pixels": same_image and pixel_sha(image) == row["pixel_sha256"][mode],
            "labels": serialize(repeated.pair.labels[mode], repeated.pair.size, dataset.classes)
            == label_file.read_text(encoding="utf-8"),
        }
    return result
