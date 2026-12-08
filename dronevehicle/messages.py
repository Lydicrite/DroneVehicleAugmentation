import errno
import json
import re
from xml.etree import ElementTree


PROFILES = {
    "baseline": "Без обработки", "geometry": "Только геометрия", "full": "Полный конвейер",
    "val": "Валидационная выборка", "test": "Тестовая выборка",
}

SKIP_REASONS = {
    "probability": "шаг не выпал при случайном выборе",
    "no verified same-altitude references": "нет эталонов с той же подтверждённой высоты",
    "no RGB training references": "нет RGB-эталонов в обучающем разделе",
    "insufficient distinct source pairs": "недостаточно разных пар-источников",
    "patch has no opaque center": "у участка нет непрозрачной центральной части",
    "no patch avoids partial objects": "каждый участок пересекает границу хотя бы одного объекта",
}

DROP_REASONS = {
    "invalid_coordinates": "некорректные координаты",
    "nonfinite": "координаты содержат бесконечность или неопределённое число",
    "degenerate": "вырожденная рамка",
    "outside": "за границей кадра",
    "visibility": "низкая видимость",
    "min_side": "рамка слишком мала",
    "occluded_by_patch": "объект перекрыт вставленным участком",
}


CONSOLE_LABELS = {
    "root": "Папка датасета", "classes": "Классы", "splits": "Разделы",
    "train": "Обучение", "val": "Валидация", "test": "Тестирование",
    "rgb": "RGB", "ir": "ИК", "rgb_labels": "Разметка RGB", "ir_labels": "Разметка ИК",
    "pairs": "Пары", "missing": "Отсутствующие данные", "folders": "Папки",
    "sample_import_dropped": "Отброшенная разметка в проверенных парах", "density": "Предел плотности",
    "class_name": "Идентификатор алгоритма", "title": "Название",
    "probability": "Вероятность", "selection_weight": "Вес при выборе", "modalities": "Модальности",
    "parameters": "Параметры", "default": "По умолчанию", "bounds": "Границы", "choices": "Варианты",
    "integer": "Целое число", "additional_pairs": "Дополнительные пары", "box_effect": "Влияние на рамки",
    "deterministic_for_seed": "Воспроизводится при одинаковом seed",
    "full_profile_probability": "Вероятность в полном профиле",
    "full_profile_probability_when_all_photometric_steps_are_eligible": "Вероятность при доступности всех фотометрических шагов",
    "eligibility": "Условия применения", "probability_after_accepted_spatial_step": "Вероятность после геометрического шага",
    "completed": "Сохранено", "rejected": "Отклонено", "error": "Ошибок",
    "input_boxes": "Исходных рамок", "output_boxes": "Итоговых рамок", "import_dropped": "Отброшено при импорте",
    "density_rejections": "Отклонения по плотности", "steps": "Шаги", "reasons": "Причины",
    "discard_fraction": "Доля отброшенных рамок", "export_error": "Ошибка экспорта", "max_px": "Максимум, пиксели",
    "mean_px": "Среднее, пиксели", "p95_px": "95-й процентиль, пиксели", "coordinates": "Координаты",
    "rounding_at_boundary": "Округления у границы", "cancelled": "Отменено", "elapsed_seconds": "Время, секунды",
    "pixels": "Совпадение пикселей", "labels": "Совпадение разметки",
} | {key: PROFILES[key] for key in ("baseline", "geometry", "full")}


def drop_reason(code):
    if code.startswith("unknown_class:"):
        return f"неизвестный класс «{code.partition(':')[2]}»"
    return DROP_REASONS.get(code, code)


def console_labels(value):
    """Переводит подписи для терминала, сохраняя технические идентификаторы."""
    if isinstance(value, dict):
        return {CONSOLE_LABELS.get(key, drop_reason(key)): console_labels(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [console_labels(item) for item in value]
    return value


def error_message(error):
    """Формирует русскоязычное сообщение для интерфейса и консоли."""
    if isinstance(error, json.JSONDecodeError):
        return f"Некорректный JSON. Строка {error.lineno}, столбец {error.colno}."
    if isinstance(error, ElementTree.ParseError):
        line, column = error.position
        return f"Некорректный XML. Строка {line}, столбец {column + 1}."
    if isinstance(error, UnicodeError):
        return "Не удалось прочитать или записать текст в нужной кодировке."
    if isinstance(error, InterruptedError) or isinstance(error, KeyboardInterrupt):
        return "Операция отменена."
    if isinstance(error, OSError):
        descriptions = {
            errno.ENOENT: "Файл или папка не найдены.",
            errno.EACCES: "Отказано в доступе.",
            errno.EPERM: "Действие запрещено.",
            errno.EEXIST: "Файл или папка уже существуют.",
            errno.ENOTDIR: "В пути ожидалась папка.",
            errno.EISDIR: "Указана папка вместо файла.",
            errno.ENOSPC: "Недостаточно места на диске.",
        }
        message = descriptions.get(error.errno, "Не удалось выполнить операцию с файлом или устройством.")
        if error.filename:
            message += f" Путь «{error.filename}»."
        code = getattr(error, "winerror", None)
        if code is not None:
            message += f" Код Windows {code}."
        return message
    if isinstance(error, KeyError) and error.args:
        return f"Отсутствует ожидаемое поле или идентификатор «{error.args[0]}»."
    if isinstance(error, ImportError) and error.name:
        return f"Не удалось загрузить модуль «{error.name}»."
    message = str(error)
    if re.match(r"\s*[А-Яа-яЁё]", message):
        return message
    if isinstance(error, (ValueError, TypeError)):
        return "Получено недопустимое значение или неверный тип данных."
    if isinstance(error, SyntaxError):
        return "Во входных данных обнаружена синтаксическая ошибка."
    return f"Не удалось завершить операцию. Тип ошибки {type(error).__name__}."
