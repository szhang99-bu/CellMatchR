"""Check saved micro-SAM2 selection, prediction and resume without starting a GPU."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from cellmatchr import parameter_wizard_compute as wizard, segmentation as seg
from cellmatchr.batch_processing import batch_settings_issue
from cellmatchr.config import (DEFAULT_CONFIG, PROJECT_CONFIG_FILE, channel_model_groups,
                              channel_model_passes, channel_model_run_identity)
from cellmatchr.launcher import (CellMatchrLauncher, _browse_microsam_checkpoint,
                                _model_wizard_options, _validate_microsam2_checkpoint)
from cellmatchr.model_wizard_archive import load
from cellmatchr.retraining import export_trained_model, list_trained_models
from cellmatchr.segmentation_runs import (check_run_settings, legacy_model_settings,
                                          prediction_settings, save_run_settings, saved_run_settings)


class MicroSam2SelectionTests(unittest.TestCase):
    def setUp(self):
        self.project = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.path = str(self.project / "Test weights.pt")
        with ZipFile(self.path, "w") as archive:
            archive.writestr("archive/data.pkl", b"test")
        self.app = object.__new__(CellMatchrLauncher)
        self.app._vars = {}
        self.app._is_running = Mock(return_value=False)
        self.app.config = self.cfg = dict(
            DEFAULT_CONFIG, project_output_folder=str(self.project), input_root_folder=str(self.project),
            seg_channels="1", seg_backend="microsam2", seg_microsam2_model_path=self.path,
            seg_microsam2_model="hvit_s_cells", seg_microsam2_preprocess_mode="tile_clahe_mild",
        )

    def test_picker_filters_weights_and_rejects_json_or_missing_files(self):
        with patch("cellmatchr.launcher.filedialog.askopenfilename", return_value=self.path) as choose:
            self.assertEqual(_browse_microsam_checkpoint(None, sam2=True), self.path)
        self.assertEqual(choose.call_args.kwargs["filetypes"][0][1], ("*.pt", "*.PT"))
        for filename in ("model.json", "missing.pt", "bad.pt", "wrong.pth"):
            path = self.project / filename
            if filename != "missing.pt":
                path.write_text("{}")
            with self.assertRaisesRegex(ValueError, r"micro-SAM2 .*\.pt"):
                _validate_microsam2_checkpoint(str(path))

    def test_model_wizard_can_switch_back_to_builtin_without_inheriting_checkpoint(self):
        record = dict(name="NR2B", backend="microsam2", model_path=self.path, preprocess="raw_percentile",
                      channel=1, record_dir="example")
        exported = export_trained_model(record, str(self.project))
        weights = str(exported / "trained_model.pt")
        _validate_microsam2_checkpoint(weights)
        with patch("cellmatchr.retraining.model_library_root", return_value=self.project):
            self.assertEqual(list_trained_models("", "microsam2")[0]["model_path"], weights)
            options, defaults = _model_wizard_options(self.cfg)
        trained = next(value for label, value in options.items() if "NR2B" in label)
        builtin = next(options[key] for key in defaults if options[key]["seg_backend"] == "microsam2")
        self.assertEqual(trained["seg_microsam2_model_path"], weights)
        self.assertEqual(trained["seg_microsam2_preprocess_mode"], "raw_percentile")
        self.assertEqual(builtin["seg_microsam2_model_path"], "")
        self.assertNotIn("seg_preprocess_mode", trained)
        with ExitStack() as resources, patch.object(wizard, "MicroSam2") as make:
            for settings, expected in [(trained, weights), (builtin, builtin["seg_microsam2_model"])]:
                wizard._setup_backend({**self.cfg, **settings}, resources)
                self.assertEqual(make.call_args.args[0], expected)

    def test_old_preview_reopens_builtin_and_never_matches_trained_weights(self):
        old = {"seg_backend": "microsam2", "seg_microsam2_model": "hvit_s_cells"}
        item = {"name": "SAM2", "overlay": "image.png"}
        data = dict(version=1, models={"SAM2": old}, signature=old, box=[0, 0, 4, 4],
                    chosen="SAM2", results=[item], original="image.png",
                    preview={"source_path": ["image", 0, 0], "scene": None}, channel=1, model_identity=None)
        (self.project / "image.png").touch()
        (self.project / "comparison.json").write_text(json.dumps(data))
        restored = load(self.project)
        self.assertEqual(restored["models"]["SAM2"]["seg_microsam2_model_path"], "")
        key = self.app._archived_preview_key(restored)
        self.assertFalse(self.app._preview_matches(key, self.cfg, [1]))

    def test_segmentation_and_legacy_identity_round_trip(self):
        config = self.project / PROJECT_CONFIG_FILE
        config.write_text(json.dumps(self.cfg))
        with patch.dict(vars(seg)), ExitStack() as resources, patch.object(seg, "MicroSam2") as make:
            seg._apply_config(str(config))
            seg._prediction_models(resources, "cpu")
            make.assert_called_once_with(self.path, "cpu")
            identity = seg._run_identity()
            self.assertEqual(identity, self.app._segmentation_identity_from_config())
            self.assertEqual(legacy_model_settings(identity)["seg_microsam2_model_path"], self.path)
            self.assertEqual(seg._current_prediction_settings()["seg_microsam2_model_path"], self.path)
        (self.project / "image.tif").touch()
        self.assertIsNone(batch_settings_issue(self.cfg))
        self.cfg["seg_microsam2_model_path"] = self.path + ".missing"
        self.assertEqual(batch_settings_issue(self.cfg)[0], 2)

    def test_previous_run_records_without_sam2_path_remain_resumable(self):
        folder = self.project / "Segmentation"
        self.cfg.update(seg_microsam2_model_path="", seg_channels="0,1",
                        seg_per_channel_models_enabled=True)
        identity = channel_model_run_identity(self.cfg, channel_model_groups(self.cfg))
        self.assertNotIn("seg_microsam2_model_path", identity["channel_models"]["1"])
        settings = prediction_settings(dict(self.cfg, seg_per_channel_models=identity["channel_models"]))
        old = dict(settings)
        old.pop("seg_microsam2_model_path")
        save_run_settings(folder, old, self.project, self.project, resume=False)
        check_run_settings(folder, settings, resume=True)
        with self.assertRaisesRegex(ValueError, "microsam2 model path"):
            check_run_settings(folder, dict(settings, seg_microsam2_model_path=self.path), resume=True)

    def test_select_after_training_stages_an_editable_draft_and_keeps_the_original(self):
        self.cfg.update(seg_backend="microsam", seg_microsam2_model_path="", seg_resume=True,
                        seg_input_subfolder="Segmentation", seg_step_run="Segmentation")
        folder = self.project / "Segmentation"
        original = prediction_settings(self.cfg)
        save_run_settings(folder, original, self.project, self.project, resume=False)
        self.app._stage_retrained_model(str(self.project), "microsam2", self.path, "native", 1)
        self.assertEqual(self.cfg["seg_backend"], "microsam2")
        self.assertEqual(self.cfg["seg_microsam2_model_path"], self.path)
        self.assertEqual(self.cfg["seg_microsam2_preprocess_mode"], "native")
        self.assertEqual(self.cfg["seg_preprocess_mode"], original["seg_preprocess_mode"])
        self.assertEqual(self.cfg["seg_new_run_name"], "Segmentation_2")
        self.assertFalse(self.cfg["seg_step_run"])
        self.assertFalse(self.cfg["seg_resume"])
        self.assertEqual(saved_run_settings(folder)["settings"], original)
        self.assertEqual(self.cfg["seg_input_subfolder"], "Segmentation")

    def test_channel_assignment_splits_model_passes_without_changing_other_channels(self):
        self.cfg.update(seg_channels="0,1,2", seg_per_channel_models_enabled=True,
                        seg_microsam2_model_path="", seg_per_channel_models={})
        self.app._stage_retrained_model(str(self.project), "microsam2", self.path, "native", 1)
        groups = channel_model_groups(self.cfg)
        self.assertEqual(len(channel_model_passes(groups)), 2)
        by_channel = {ch: settings for channels, settings in groups for ch in channels}
        self.assertEqual(by_channel[1]["seg_microsam2_model_path"], self.path)
        self.assertEqual(by_channel[0]["seg_microsam2_model_path"], "")
        self.assertEqual(by_channel[2]["seg_microsam2_preprocess_mode"], "tile_clahe_mild")
