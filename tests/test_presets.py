import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dronevehicle.gui_images import fit_image
from dronevehicle.presets import DEFAULT_PRESET, PresetStore, initial_preset_folder, remember_preset_folder


class ProcessingPresets(unittest.TestCase):
    def test_roundtrip_preserves_order_settings_and_enabled_flags(self):
        steps = (
            (False, {"name": "Rotate", "parameters": {"angle": 180}, "probability": 0.6}),
            (True, {"name": "GaussianNoise", "parameters": {"sigma_ir": 3}, "modality": "ir"}),
        )
        with TemporaryDirectory() as directory:
            store = PresetStore(directory)
            self.assertFalse(store.path.exists())
            preset_id = store.add("Мой пресет", steps)
            store.set_steps(preset_id, tuple(reversed(steps)))
            reopened = PresetStore(directory)
            self.assertEqual(reopened.selected, preset_id)
            preset = reopened.presets[preset_id]
            self.assertEqual(preset.steps, tuple(reversed(steps)))
            self.assertEqual(preset.settings(37)["steps"], [steps[1][1]])
            self.assertEqual(preset.settings(37)["seed"], 37)
            reopened.remove(preset_id)
            self.assertEqual(PresetStore(directory).selected, DEFAULT_PRESET)

    def test_builtins_cannot_be_changed_or_removed(self):
        with TemporaryDirectory() as directory:
            store = PresetStore(directory)
            for key, preset in store.presets.items():
                self.assertTrue(preset.built_in)
                with self.assertRaises(ValueError):
                    store.remove(key)
                with self.assertRaises(ValueError):
                    store.set_steps(key, ())
            self.assertFalse(store.path.exists())

    def test_stale_store_does_not_overwrite_newer_file(self):
        with TemporaryDirectory() as directory:
            first, second = PresetStore(directory), PresetStore(directory)
            expected = first.add("Внешнее изменение")
            with self.assertRaisesRegex(ValueError, "был изменён"):
                second.add("Локальная копия")
            self.assertEqual(PresetStore(directory).selected, expected)

    def test_remembers_folder_for_each_import_profile(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            folder = parent / "other"
            folder.mkdir()
            profile = parent / "dataset.json"
            second = parent / "example.json"
            self.assertEqual(initial_preset_folder(profile), parent.resolve())
            remember_preset_folder(profile, folder)
            self.assertEqual(initial_preset_folder(profile), folder.resolve())
            self.assertEqual(initial_preset_folder(second), parent.resolve())

    def test_invalid_steps_are_rejected_after_loading(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "processing_presets.json"
            invalid = {"version": 1, "presets": [{"id": "test", "title": "Проверка", "steps": [
                {"enabled": False, "name": "GaussianNoise", "parameters": {"sigma_ir": 31}},
            ]}]}
            contents = json.dumps(invalid)
            path.write_text(contents, encoding="utf-8")
            with self.assertRaises(ValueError):
                PresetStore(directory)
            self.assertEqual(path.read_text(encoding="utf-8"), contents)

    def test_picture_area_can_upscale_and_keeps_each_aspect_ratio(self):
        self.assertEqual(fit_image((640, 512), (1200, 900)), (1125, 900))
        self.assertEqual(fit_image((512, 640), (400, 200)), (160, 200))
        self.assertEqual(fit_image((640, 512), (200, 400)), (200, 160))


if __name__ == "__main__":
    unittest.main()
