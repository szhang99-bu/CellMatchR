"""Offline inventory checks using tiny stand-ins outside the user's caches."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cellmatchr.training_models import (brightfield_input_note, model_status, preset_recommendation,
                                        project_preprocessing, saved_input_note, schedule_note,
                                        training_input_choices, training_models, training_preprocessing)


class TrainingModelsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sam = self.root / "sam" / "models"
        self.sam2 = self.root / "sam2" / "model-cache" / "models"
        self.cellpose = self.root / "cellpose"
        self.keras = self.root / "keras"
        env = patch.dict(os.environ, {
            "MICROSAM_CACHEDIR": str(self.sam.parent),
            "CELLMATCHR_MICROSAM2_HOME": str(self.sam2.parent.parent),
            "CELLPOSE_LOCAL_MODELS_PATH": str(self.cellpose),
            "KERAS_HOME": str(self.keras),
        })
        env.start()
        self.addCleanup(env.stop)

    def test_recommendation_follows_family_and_modality(self):
        for family, label in (("microsam", "Micro-SAM"), ("cellpose", "Cellpose-SAM"),
                              ("stardist", "StarDist"), ("microsam2", "Micro-SAM2")):
            for bright in (True, False):
                text = preset_recommendation(family, bright)
                self.assertIn(label, text)
                self.assertIn("brightfield" if bright else "confocal", text)
                self.assertIn("Recommended start", text)
                note = schedule_note(family, bright)
                self.assertEqual("brightfield pilot" in note, not bright)
                self.assertEqual("Experimental" in note, family == "stardist")

    def test_saved_input_mismatch_including_unavailable_and_mixed_choices(self):
        modes = ["native", "brightfield_invert"]
        self.assertEqual(saved_input_note("native", modes, ["native"]), "")
        self.assertEqual(saved_input_note("", modes, ["native"]), "")
        self.assertEqual(saved_input_note("unknown", modes, ["native"]), "")
        self.assertIn("Starting weights used", saved_input_note("native", modes, modes))
        self.assertIn("unavailable", saved_input_note("brightfield_invert", ["native"], ["native"]))

    def test_starting_models_match_supported_trainers(self):
        models = training_models("microsam")
        self.assertEqual(models[0], "vit_b_lm")
        self.assertCountEqual(models, [
            "vit_b_lm", "vit_l_lm", "vit_b", "vit_l", "vit_h",
            "vit_b_histopathology", "vit_l_histopathology", "vit_h_histopathology",
            "vit_b_medical_imaging", "vit_b_em_organelles", "vit_l_em_organelles",
        ])
        self.assertEqual(training_models("cellpose"), ["cpsam"])
        self.assertEqual(training_models("stardist"), ["2D_versatile_fluo"])
        self.assertEqual(training_models("microsam2"),
                         ["hvit_b_cells", "hvit_t_cells", "hvit_s_cells", "hvit_l_cells"])
        self.assertEqual(model_status("unknown", ""), "Unsupported")

    def test_project_preprocessing_uses_current_channel_and_family(self):
        config = dict(seg_channels="0, 1", seg_per_channel_models_enabled=True,
                      seg_preprocess_mode="tile_clahe",
                      seg_per_channel_models={
                          "0": dict(seg_backend="cellpose", seg_preprocess_mode="native"),
                          "1": dict(seg_backend="microsam2", seg_microsam2_preprocess_mode="raw_percentile")})
        self.assertEqual(project_preprocessing(config, 0), "native")
        self.assertEqual(project_preprocessing(config, "1"), "raw_percentile")
        self.assertEqual(project_preprocessing(config, "3"), "tile_clahe")
        config.update(seg_per_channel_models_enabled=False)
        self.assertEqual(project_preprocessing(config, 0), "tile_clahe")
        self.assertEqual(training_preprocessing("native", "cellpose", True), "native")
        self.assertEqual(training_preprocessing("native", "microsam", True), "brightfield_invert")
        self.assertEqual(training_preprocessing("native", "stardist", False), "raw_percentile")
        self.assertEqual(training_preprocessing("tile_clahe", "microsam", True), "tile_clahe")

    def test_confocal_and_fluorescence_never_offer_or_inherit_inversion(self):
        for kind, signal in (("czi", "brightfield"), ("vsi", "fluorescence")):
            config = dict(input_type=kind, slide_signal_type=signal, seg_preprocess_mode="brightfield_invert")
            self.assertEqual(project_preprocessing(config, 0), "local_bg_subtract")
            for backend in ("microsam", "stardist", "cellpose", "microsam2"):
                choices = training_input_choices("brightfield_invert", backend, False)
                self.assertNotIn("brightfield_invert", choices)
                self.assertNotIn("brightfield", " ".join(choices.values()).lower())

    def test_brightfield_inversion_is_the_project_setting_only(self):
        for backend in ("microsam", "stardist", "cellpose", "microsam2"):
            choices = training_input_choices("brightfield_invert", backend, True)
            self.assertEqual(next(iter(choices.items())), ("brightfield_invert", "Project setting"))
            self.assertNotIn("invert", " ".join(choices.values()).lower())
            self.assertIn("automatically inverts", brightfield_input_note(choices))
            self.assertEqual(choices["raw_percentile"], "Percentile scaling")
            self.assertEqual(len(set(choices.values())), len(choices))
            self.assertEqual("native" in choices, backend in ("cellpose", "microsam2"))

    def test_existing_brightfield_modes_and_native_fallback(self):
        for mode in ("native", "raw_percentile", "tile_clahe"):
            choices = training_input_choices(mode, "cellpose", True)
            self.assertEqual(next(iter(choices)), mode)
            self.assertIn("Project setting", choices[mode])
            self.assertNotIn("brightfield_invert", choices)
            self.assertIn("No inversion", brightfield_input_note(choices))
        fallback = training_input_choices("native", "microsam", True)
        self.assertEqual(next(iter(fallback.items())), ("brightfield_invert", "Brightfield default"))
        self.assertNotIn("native", fallback)

    def test_saved_input_keeps_project_first_and_respects_modality(self):
        choices = training_input_choices("native", "cellpose", True, "brightfield_invert")
        self.assertEqual(next(iter(choices)), "native")
        self.assertEqual(choices["brightfield_invert"], "Saved model setting")
        self.assertIn("No inversion", brightfield_input_note(choices, "native"))
        self.assertIn("automatically inverts", brightfield_input_note(choices, "brightfield_invert"))
        choices = training_input_choices("native", "cellpose", False, "brightfield_invert")
        self.assertNotIn("brightfield_invert", choices)
        choices = training_input_choices("tile_clahe", "stardist", False, "raw_percentile")
        self.assertIn("Saved model setting", choices["raw_percentile"])

    def test_microsam_requires_decoder_only_for_specialized_models(self):
        self.sam.mkdir(parents=True)
        for name in training_models("microsam"):
            with self.subTest(model=name):
                self.assertEqual(model_status("microsam", name), "Not downloaded")
                (self.sam / name).write_bytes(b"encoder")
                if name not in ("vit_b", "vit_l", "vit_h"):
                    decoder = self.sam / f"{name}_decoder"
                    self.assertEqual(model_status("microsam", name), "Incomplete")
                    decoder.touch()
                    self.assertEqual(model_status("microsam", name), "Incomplete")
                    decoder.write_bytes(b"decoder")
                self.assertEqual(model_status("microsam", name), "Downloaded")
        self.assertEqual(model_status("microsam", ""), "Downloaded")
        (self.sam / "vit_b_lm").unlink()
        self.assertEqual(model_status("microsam", ""), "Incomplete")

    def test_microsam2_requires_matching_pair_in_its_own_cache(self):
        self.sam.mkdir(parents=True)
        self.sam2.mkdir(parents=True)
        for name in training_models("microsam2"):
            with self.subTest(model=name):
                (self.sam / name).write_bytes(b"other cache")
                (self.sam / f"{name}_decoder").write_bytes(b"other cache")
                self.assertEqual(model_status("microsam2", name), "Not downloaded")
                (self.sam2 / name).write_bytes(b"encoder")
                self.assertEqual(model_status("microsam2", name), "Incomplete")
                decoder = self.sam2 / f"{name}_decoder"
                decoder.touch()
                self.assertEqual(model_status("microsam2", name), "Incomplete")
                decoder.write_bytes(b"decoder")
                self.assertEqual(model_status("microsam2", name), "Downloaded")
        self.assertEqual(model_status("microsam2", ""), "Downloaded")
        other = self.root / "old.pth"
        other.write_bytes(b"version one weights")
        self.assertEqual(model_status("microsam2", str(other)), "Incompatible")

    def test_cellpose_and_stardist_cache_layouts(self):
        self.cellpose.mkdir()
        (self.cellpose / "cpsam").touch()
        self.assertEqual(model_status("cellpose", "cpsam"), "Incomplete")
        (self.cellpose / "cpsam").write_bytes(b"weights")
        self.assertEqual(model_status("cellpose", ""), "Downloaded")
        name = "2D_versatile_fluo"
        archive = self.keras / "models" / "StarDist2D" / name / f"{name}.zip"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"broken")
        self.assertEqual(model_status("stardist", name), "Incomplete")
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("weights_best.h5", b"weights")
        self.assertEqual(model_status("stardist", name), "Downloaded")

    def test_local_weights_and_stardist_folder(self):
        for backend, name in (("cellpose", "my model"), ("microsam", "my model.pth"),
                              ("microsam2", "my model.pt")):
            path = self.root / name
            self.assertEqual(model_status(backend, str(path)), "Missing file")
            path.touch()
            self.assertEqual(model_status(backend, str(path)), "Incomplete")
            path.write_bytes(b"weights")
            self.assertEqual(model_status(backend, str(path)), "Local file")
        base = self.root / "my StarDist"
        self.assertEqual(model_status("stardist", str(base)), "Missing folder")
        base.mkdir()
        config = base / "config.json"
        config.write_text('{"n_dim": 2, "n_channel_in": 1}')
        self.assertEqual(model_status("stardist", str(base)), "Incomplete")
        (base / "weights_best.h5").write_bytes(b"weights")
        self.assertEqual(model_status("stardist", str(base)), "Local folder")
        for text in ('{"n_dim": 3}', '{"n_channel_in": 3}'):
            config.write_text(text)
            self.assertEqual(model_status("stardist", str(base)), "Incompatible")
        config.write_text("malformed")
        self.assertEqual(model_status("stardist", str(base)), "Incomplete")

    def test_inventory_does_not_import_ml_frameworks_or_create_missing_caches(self):
        # -S excludes installed packages even when the full training environment exists.
        code = """
from cellmatchr.training_models import training_models, model_status
for trainer in ("microsam", "cellpose", "stardist", "microsam2"):
    for base in training_models(trainer):
        assert model_status(trainer, base) == "Not downloaded"
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code],
                       cwd=Path(__file__).resolve().parents[1], check=True)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
