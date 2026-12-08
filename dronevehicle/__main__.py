import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .dataset import Dataset
from .domain import MODALITIES, ROOT
from .jobs import batch, replay
from .messages import console_labels, error_message
from .pipeline import ALGORITHMS, profile_config


class RussianHelpFormatter(argparse.HelpFormatter):
    def _format_usage(self, usage, actions, groups, prefix):
        return super()._format_usage(usage, actions, groups, "Использование: " if prefix is None else prefix)


class RussianArgumentParser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, add_help=False, formatter_class=RussianHelpFormatter)
        self._positionals.title = "позиционные аргументы"
        self._optionals.title = "параметры"
        self.add_argument("-h", "--help", action="help", help="показать справку")

    def error(self, message):
        translations = {
            "the following arguments are required: ": "не указаны обязательные аргументы: ",
            "unrecognized arguments: ": "неизвестные аргументы: ",
            "ambiguous option: ": "неоднозначный параметр: ",
            " could match ": " может означать ",
            "invalid int value: ": "ожидалось целое число, получено ",
            "invalid choice: ": "недопустимый вариант ",
            " (choose from ": " (доступные варианты: ",
            "expected one argument": "ожидалось одно значение",
            "ignored explicit argument ": "параметр не принимает значение ",
            "argument ": "аргумент ",
        }
        for original, translated in translations.items():
            message = message.replace(original, translated)
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: ошибка: {message}\n")


def display(value):
    if sys.stdout.isatty():
        value = console_labels(value)
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = RussianArgumentParser(description="Аугментация DroneVehicle · вариант 8")
    parser.add_argument("--dataset", type=Path, default=ROOT / "config" / "dataset.json",
                        metavar="ПРОФИЛЬ", help="путь к JSON-профилю импорта")
    sub = parser.add_subparsers(dest="command", title="команды", metavar="КОМАНДА")
    inspect = sub.add_parser("inspect-dataset", help="проверить индекс и образцы пар")
    inspect.add_argument("--samples", type=int, default=2, metavar="ЧИСЛО",
                         help="сколько пар проверить в каждом разделе")
    inspect.add_argument("--density", action="store_true", help="показать предел плотности разметки")
    sub.add_parser("describe", help="показать параметры и модальности алгоритмов")
    batch_cmd = sub.add_parser("batch", help="обработать и сохранить раздел")
    batch_cmd.add_argument("--split", choices=("train", "val", "test"), default="train", help="раздел датасета")
    batch_cmd.add_argument("--profile", choices=("baseline", "geometry", "full", "custom"), help="режим обработки")
    batch_cmd.add_argument("--pipeline", type=Path, default=ROOT / "config" / "pipeline.json",
                           metavar="ПРОФИЛЬ", help="путь к JSON-профилю обработки")
    batch_cmd.add_argument("--seed", type=int, metavar="ЧИСЛО", help="начальное целое число генератора")
    batch_cmd.add_argument("--output", type=Path, required=True, metavar="ПАПКА", help="папка результатов")
    batch_cmd.add_argument("--limit", type=int, metavar="ЧИСЛО", help="предел числа исходных пар")
    batch_cmd.add_argument("--outputs", type=int, default=1, metavar="ЧИСЛО", help="результатов на исходную пару")
    replay_cmd = sub.add_parser("replay", help="сверить повторный результат с сохранённым")
    replay_cmd.add_argument("run", type=Path, metavar="ПАПКА", help="папка сохранённого запуска")
    replay_cmd.add_argument("output_id", metavar="ИДЕНТИФИКАТОР", help="идентификатор результата")
    evaluate_cmd = sub.add_parser("evaluate", help="сравнить три профиля на детекторе")
    evaluate_cmd.add_argument("--output", type=Path, required=True, metavar="ПАПКА", help="папка оценки")
    evaluate_cmd.add_argument("--weights", type=Path, default=ROOT / "datasets" / "yolo11n.pt",
                              metavar="ФАЙЛ", help="файл весов детектора")
    evaluate_cmd.add_argument("--epochs", type=int, default=30, metavar="ЧИСЛО", help="число эпох обучения")
    evaluate_cmd.add_argument("--imgsz", type=int, default=640, metavar="ПИКСЕЛИ", help="размер входного изображения")
    evaluate_cmd.add_argument("--batch-size", type=int, default=8, metavar="ЧИСЛО", help="размер пакета обучения")
    evaluate_cmd.add_argument("--device", default="0", metavar="УСТРОЙСТВО", help="номер видеокарты или cpu")
    evaluate_cmd.add_argument("--max-det", type=int, default=1000, metavar="ЧИСЛО", help="предел обнаружений на кадр")
    for split, label in (("train", "обучения"), ("val", "валидации"), ("test", "теста")):
        evaluate_cmd.add_argument(f"--{split}-limit", type=int, metavar="ЧИСЛО", help=f"предел числа пар для {label}")
    args = parser.parse_args(argv)
    if args.command is None:
        from .gui import launch

        launch(args.dataset)
        return 0
    if args.command == "describe":
        config = profile_config()
        probabilities = config["probabilities"]
        weights = config["weights"]
        items = []
        for item in ALGORITHMS.values():
            weight = weights.get(item.name, 1.0)
            entry = item.describe(selection_weight=weight)
            if item.kind == "geometry":
                total = sum(weights.get(other.name, 1.0) for other in ALGORITHMS.values()
                            if other.kind == "geometry")
                entry["full_profile_probability"] = probabilities["geometry"] * weight / total if total else 0
            elif item.kind == "photo":
                chances = {}
                for mode in item.modalities:
                    eligible = [other for other in ALGORITHMS.values()
                                if other.kind == "photo" and mode in other.modalities]
                    total = sum(weights.get(other.name, 1.0) for other in eligible)
                    chances[mode] = probabilities["photometry"] * weight / total if total else 0
                entry["full_profile_probability_when_all_photometric_steps_are_eligible"] = chances
                if item.name == "StatisticalColorTransfer":
                    entry["eligibility"] = "Нужен хотя бы один обучающий эталон с той же подтверждённой высоты."
            elif item.kind == "composition":
                entry["full_profile_probability"] = probabilities[item.name]
            else:
                entry["probability_after_accepted_spatial_step"] = 1.0
            items.append(entry)
        display(items)
        return 0
    dataset = Dataset(args.dataset)
    if args.command == "inspect-dataset":
        result = {"root": str(dataset.root), "classes": dataset.classes, "splits": {}}
        for split in dataset.config["splits"]:
            ids = dataset.ids(split)
            counts = {mode: Counter() for mode in MODALITIES}
            for pair_id in ids[:args.samples]:
                _, dropped = dataset.load_with_report(split, pair_id)
                for mode in MODALITIES:
                    counts[mode].update(dropped[mode])
            result["splits"][split] = {"pairs": len(ids), "missing": dataset.missing[split],
                                        "sample_import_dropped": counts}
        if args.density:
            result["density"] = dataset.density()
        display(result)
        return int(not any(dataset.index.values()))
    if args.command == "batch":
        config = profile_config(args.pipeline, args.profile)
        if args.seed is not None:
            config["seed"] = args.seed
        if args.limit is not None and args.limit < 1:
            batch_cmd.error("значение --limit должно быть положительным")

        def progress(index, total, status):
            if index <= 5 or index % 50 == 0 or index == total:
                print(f"{index}/{total} {status}", flush=True)

        display(batch(dataset, config, args.split, args.output, args.outputs, args.limit, progress))
    elif args.command == "replay":
        result = replay(dataset, args.run, args.output_id)
        display(result)
        return int(not all(all(mode.values()) for mode in result.values()))
    elif args.command == "evaluate":
        from .evaluation import evaluate

        result = evaluate(dataset, profile_config(), args.output, args.weights, epochs=args.epochs,
                          imgsz=args.imgsz, batch_size=args.batch_size, device=args.device,
                          max_det=args.max_det, train_limit=args.train_limit, val_limit=args.val_limit,
                          test_limit=args.test_limit, progress=lambda status: print(status, flush=True))
        display({mode: {profile: {key: scores["canonical"][key] for key in ("mAP@0.5", "mAP@0.5:0.95")}
                        for profile, scores in modes.items()} for mode, modes in result["results"].items()})
        return int(not all(scores["roundtrip_passed"] for modes in result["results"].values()
                           for scores in modes.values()))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt as exc:
        print(error_message(exc), file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"Ошибка. {error_message(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
