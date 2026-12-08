from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dronevehicle.augmentations import color, composition, filters, noise, spatial
from dronevehicle.domain import Annotation, FramePair, MODALITIES, rectangle
from dronevehicle.evaluation import metrics
from dronevehicle.export import read_pair_annotations, write_pair
from dronevehicle.jobs import save_preview, replay
from dronevehicle.pipeline import ALGORITHMS, DensityExceeded, profile_config, run_pipeline, validate_config


def example(pair_id="001", offset=0):
    base = np.arange(64 * 96, dtype=np.float32).reshape(64, 96) % 192 + offset
    rgb = np.stack((base, base / 2, base / 3), axis=2)
    labels = {
        "rgb": (Annotation(f"{pair_id}/rgb/0", "train/" + pair_id, "rgb", "car",
                           rectangle(12, 12, 20, 20), occluded=True, truncated=False),),
        "ir": (Annotation(f"{pair_id}/ir/0", "train/" + pair_id, "ir", "van",
                          rectangle(36, 12, 46, 22)),),
    }
    return FramePair(pair_id, "train", {"rgb": rgb, "ir": base}, labels,
                     {"rgb": 255.0, "ir": 255.0}, (pair_id,))


class FixtureDataset:
    classes = ("car", "van", "truck", "bus", "freight_car")
    config = {"height_groups": {f"train/{i:03d}": "verified-fixture" for i in range(1, 5)}}
    color_reference_ids = ("002",)

    def __init__(self, path):
        self.path = path
        self.root = path / "raw"
        self.inputs = {f"{i:03d}": example(f"{i:03d}", i * 5) for i in range(1, 5)}
        self.maximum = 8
        self.table = color.restoration_index([self.inputs["002"].images["rgb"] / 255])

    def ids(self, split):
        return tuple(self.inputs)

    def donor(self, split, pair_id):
        return self.inputs[pair_id]

    def density(self, cancelled=lambda: False):
        return dict.fromkeys(MODALITIES, self.maximum)

    def fingerprint(self, splits):
        return "fixture"

    def load_with_report(self, split, pair_id):
        return self.inputs[pair_id], {}

    def references_for_height(self, split, pair_id):
        return self.color_reference_ids

    def color_statistics(self, references):
        image = self.inputs[references[0]].images["rgb"] / 255
        return image.mean(axis=(0, 1)), image.std(axis=(0, 1))

    def restoration_table(self):
        return self.table


def manual(name, **parameters):
    return profile_config(profile="custom") | {"steps": [{"name": name, "parameters": parameters}]}


class VariantEight(unittest.TestCase):
    def test_every_registered_operation_and_replay_seed(self):
        dataset = FixtureDataset(Path("unused"))
        base = dataset.inputs["001"]
        variants = [(name, {}) for name in ALGORITHMS]
        variants += [("Rotate", {"angle": angle}) for angle in (12, 180, 270)]
        variants += [("MeanFilter", {"size": 5}), ("ColorReduction", {"mode": "binary"}),
                     ("GradientSharpen", {"mode": "prewitt"}), ("AlphaPatchMix", {"mode": "random"})]
        for name, parameters in variants:
            with self.subTest(name=name, parameters=parameters):
                settings = manual(name, **parameters)
                validate_config(settings)
                first = run_pipeline(base, settings, dataset)
                second = run_pipeline(base, settings, dataset)
                self.assertEqual(first.attempts, second.attempts)
                self.assertTrue(any(row["status"] == "applied" for row in first.attempts[-1]))
                for mode in MODALITIES:
                    np.testing.assert_array_equal(first.pair.images[mode], second.pair.images[mode])
                    self.assertTrue(np.isfinite(first.pair.images[mode]).all())
                    for label in first.pair.labels[mode]:
                        x1, y1, x2, y2 = label.box
                        w, h = first.pair.size
                        self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)

    def test_right_angle_and_independent_labels(self):
        source = example()
        rotated, _ = spatial.spatial(source, "Rotate", {"angle": 90})
        self.assertEqual(rotated.size, (64, 96))
        self.assertEqual(rotated.labels["rgb"][0].box, (44., 12., 52., 20.))
        self.assertEqual(rotated.labels["ir"][0].box, (42., 36., 52., 46.))
        for mode in MODALITIES:
            np.testing.assert_array_equal(rotated.images[mode], np.rot90(source.images[mode], -1))

    def test_filter_invariants_and_noise_statistics(self):
        flat = np.ones((10, 15), dtype=np.float32) * 0.4
        for image in (filters.gaussian(flat, .5), filters.mean(flat, 5), filters.median(flat),
                      filters.sharpen(flat, "prewitt", .6), color.equalize(flat)):
            np.testing.assert_allclose(image, flat, atol=1e-6)
        np.testing.assert_array_equal(color.otsu(flat), np.zeros_like(flat))
        source = np.zeros((300, 500), dtype=np.float32)
        rng = np.random.default_rng(42)
        self.assertAlmostEqual(noise.gaussian(source, rng, 8).std(), 8, delta=.06)
        self.assertAlmostEqual(noise.rayleigh(source, rng, 6).mean(), 6 * np.sqrt(np.pi / 2), delta=.07)
        self.assertAlmostEqual(noise.exponential(source, rng, 9).mean(), 9, delta=.07)

    def test_mosaic_random_crops_and_density(self):
        dataset = FixtureDataset(Path("unused"))
        source = dataset.inputs["001"]
        settings = manual("Mosaic", width=96, height=64)
        result = run_pipeline(source, settings, dataset)
        tiles = result.attempts[-1][0]["tiles"]
        self.assertEqual(len(result.pair.sources), 4)
        self.assertTrue(any(row["crop"][0] > 0 and row["crop"][1] > 0 for row in tiles))
        for mode in MODALITIES:
            for label in result.pair.labels[mode]:
                tile = next(row["tile"] for row in tiles if label.pair_id.endswith("/" + row["source"]))
                x1, y1, x2, y2 = label.box
                self.assertTrue(tile[0] <= x1 < x2 <= tile[2] and tile[1] <= y1 < y2 <= tile[3])
        dataset.maximum = 0
        with self.assertRaises(DensityExceeded) as error:
            run_pipeline(source, manual("Rotate"), dataset)
        self.assertEqual(len(error.exception.attempts), settings["max_attempts"])

    def test_patch_preserves_labels_on_transition_and_moves_donor(self):
        base, donor = example(), example("002", 40)
        inside = replace(donor.labels["rgb"][0], polygon=rectangle(16, 16, 22, 22))
        crossing = replace(base.labels["ir"][0], polygon=rectangle(60, 2, 70, 10))
        donor = replace(donor, labels={"rgb": (inside,), "ir": ()})
        base = replace(base, labels={"rgb": base.labels["rgb"], "ir": (crossing,)})
        mixed, record = composition.patch_mix(base, donor, np.random.default_rng(0),
                                              "checkerboard", 32, 32, 6, 8)
        self.assertEqual([box.object_id for box in mixed.labels["rgb"]], [inside.object_id])
        self.assertEqual(mixed.labels["ir"][0].object_id, crossing.object_id)
        self.assertGreaterEqual(record["rejected_patches"], 1)
        self.assertEqual(mixed.images["ir"][0, 0], base.images["ir"][0, 0])
        self.assertEqual(mixed.images["ir"][16, 16], donor.images["ir"][16, 16])

    def test_export_roundtrip_empty_and_attributes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = example()
            source = replace(source, labels=source.labels | {"ir": ()})
            _, errors, _ = write_pair(source, root, FixtureDataset.classes)
            self.assertLess(max(errors["rgb"]["coordinates"]), 0.001)
            label = root / "train" / "labels_rgb" / "001.txt"
            self.assertRegex(label.read_text(), r"^0(?: \d\.\d{6}){4}\n$")
            restored = read_pair_annotations(root, "train", source.pair_id, FixtureDataset.classes)
            self.assertTrue(restored["rgb"][0]["occluded"])
            self.assertEqual(restored["ir"], [])
            label.write_text("0 0.500000 0.500000 0.500000 0.500000\n")
            with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
                read_pair_annotations(root, "train", source.pair_id, FixtureDataset.classes)

    def test_preview_export_matches_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = FixtureDataset(root)
            config = manual("GaussianNoise")
            source = dataset.inputs["001"]
            result = run_pipeline(source, config, dataset)
            run = root / "run"
            save_preview(run, dataset, config, source, result)
            self.assertTrue(all(all(mode.values()) for mode in replay(dataset, run, "001__000").values()))

    def test_detection_metrics(self):
        labels = {"frame": [("car", (0, 0, 20, 20)), ("van", (0, 0, 40, 50))]}
        predictions = [("frame", "car", .9, (0, 0, 20, 20))]
        score = metrics(predictions, labels, FixtureDataset.classes, .5)
        self.assertEqual(score["mAP@0.5"], .5)
        self.assertEqual(score["mAP@0.5:0.95"], .5)
        self.assertEqual(score["size_groups"]["small"], {"objects": 1, "recall": 1.0})
        self.assertEqual(score["size_groups"]["medium"], {"objects": 1, "recall": 0.0})


if __name__ == "__main__":
    unittest.main()
