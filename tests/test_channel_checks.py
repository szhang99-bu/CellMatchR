import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr import analysis, segmentation
from cellmatchr.channel_checks import blocked_samples, channel_summary, inspect_channels, read_channel_report
from cellmatchr.launcher import CellMatchrLauncher
from cellmatchr.roi_editor import _find_samples


class ChannelCheckTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.inputs = Path(directory) / "input"
        self.inputs.mkdir()
        self.run = Path(directory) / "segmentation"
        self.settings = {
            "ROOT_INPUT_FOLDER": str(self.inputs), "MAIN_OUTPUT_FOLDER": str(self.run),
            "CHANNELS_TO_PREDICT": [0, 2], "PROJECT_CHANNEL_NAMES": (),
            "SEG_BACKEND": "microsam", "CUSTOM_MODEL_PATH": "", "INPUT_TYPE": "czi",
            "CHANNEL_MODEL_GROUP": None, "DRY_RUN": False, "TEST_RUN": False,
            "RESUME": False, "SAVE_FINAL_QC_OVERLAY": False,
        }
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def image(self, stem, names):
        path = self.inputs / f"{stem}.ome.tif"
        data = np.stack([np.full((8, 9), i + 1, np.uint16) for i in range(len(names))])
        tifffile.imwrite(path, data, ome=True, photometric="minisblack",
                         metadata={"axes": "CYX", "Channel": {"Name": names}})
        return str(path), None, path.stem

    def run_segmentation(self, **settings):
        with patch.multiple(segmentation, **{**self.settings, **settings}), \
                patch.object(segmentation, "load_microsam_model", return_value=(None, None)), \
                patch.object(segmentation, "segment_by_tiling",
                             side_effect=lambda _p, _s, image, *_args, **_kwargs: image):
            return segmentation.main()

    def test_metadata_only_counts_channels_and_detects_order_changes(self):
        work = [self.image("field", ["DAPI", "GFP", "NeuN"]),
                self.image("field2", ["DAPI", "GFP", "NeuN"]),
                self.image("swapped", ["NeuN", "GFP", "DAPI"])]
        with patch.object(tifffile.TiffFile, "asarray", side_effect=AssertionError("read pixels")):
            report = inspect_channels(work, [0, 2])
        item = report["samples"][-1]
        self.assertTrue(item["different_identity"])
        self.assertFalse(item["different_count"])
        self.assertEqual(item["mapping"], {"0": 2, "2": 0})
        self.assertIn("1 awaiting approval", channel_summary(report))
        item["confirmed"] = True
        self.assertIn("0 awaiting approval", channel_summary(report))

    def test_named_project_layout_applies_even_when_all_counts_differ(self):
        field = self.image("field", ["DAPI", "GFP", "NeuN", "extra"])
        report = inspect_channels([field], [0, 2], ("DAPI", "GFP", "NeuN"))
        self.assertEqual(report["reference"][0], 3)
        self.assertTrue(report["samples"][0]["different_count"])

    def test_missing_image_skips_all_channels_and_holds_other_counts_for_review(self):
        first = self.image("standard-1", ["DAPI", "GFP", "NeuN"])[2]
        second = self.image("standard-2", ["DAPI", "GFP", "NeuN"])[2]
        missing = self.image("missing", ["DAPI", "GFP"])[2]
        mismatch = self.image("mismatch", ["DAPI", "GFP", "NeuN", "extra"])[2]
        self.assertEqual(self.run_segmentation(), 0)
        progress = json.loads((self.run / "_run_progress.json").read_text())
        self.assertEqual(progress["completed"], sorted([first, second, mismatch]))
        self.assertEqual(progress["skipped"], [missing])
        self.assertTrue(progress["finished"])
        self.assertFalse((self.run / missing).exists())
        paths = [Path(path).name for path in analysis.get_project_folders(self.run)]
        self.assertEqual(paths, [first, second])
        self.assertEqual([sample["name"] for sample in _find_samples(self.run, 0)], paths)

        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        with patch.object(launcher, "_channel_choice_dialog", return_value=None):
            self.assertFalse(launcher._resolve_channel_inclusions(str(self.run)))
        self.assertEqual(blocked_samples(self.run), {missing, mismatch})
        with patch.object(launcher, "_channel_choice_dialog", return_value=[mismatch]):
            self.assertTrue(launcher._resolve_channel_inclusions(str(self.run)))
        self.assertEqual(blocked_samples(self.run), {missing})

    def test_all_missing_does_not_load_model_or_report_success(self):
        self.image("missing-1", ["DAPI", "GFP"])
        self.image("missing-2", ["DAPI", "GFP"])
        with patch.multiple(segmentation, **self.settings), \
                patch.object(segmentation, "load_microsam_model") as load:
            self.assertEqual(segmentation.main(), 1)
        load.assert_not_called()
        data = json.loads((self.run / "_run_progress.json").read_text())
        self.assertEqual(data["n_completed"], 0)
        self.assertEqual(data["n_skipped"], 2)
        self.assertFalse(data["finished"])

    def test_desktop_review_progress_omits_excluded_samples(self):
        self.run.mkdir()
        for name in ("approved", "excluded"):
            (self.run / name).mkdir()
        (self.run / "_channel_check.json").write_text(json.dumps({"samples": [
            {"sample": "excluded", "different_count": True, "include": False},
        ]}), encoding="utf-8")

        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.config = {"project_output_folder": str(self.run.parent)}
        launcher._val_input_var = launcher._ana_input_var = Mock()
        launcher._val_input_var.get.return_value = self.run.name
        launcher._vars = {"ana_red_channel": Mock(), "ana_coloc_enabled": Mock()}
        launcher._vars["ana_red_channel"].get.return_value = "0"
        launcher._vars["ana_coloc_enabled"].get.return_value = False
        launcher._val_prog_frame = Mock(**{"winfo_children.return_value": []})
        launcher._ana_val_status_frame = Mock(**{"winfo_children.return_value": []})
        with patch("cellmatchr.launcher.tk.Label"), patch("cellmatchr.launcher.tk.Frame"), \
                patch.object(launcher, "_detect_predicted_channels", return_value=["0"]), \
                patch.object(launcher, "_get_val_status_for_channel", return_value="none") as status:
            for refresh in (launcher._refresh_val_status, launcher._refresh_ana_val_status):
                refresh()
                status.assert_called_once_with(str(self.run / "approved"), 0)
                status.reset_mock()

    def test_confirmed_mapping_is_used_for_raw_and_predicted_tiffs_on_resume(self):
        self.image("first", ["DAPI", "GFP", "NeuN"])
        self.image("second", ["DAPI", "GFP", "NeuN"])
        swapped = self.image("swapped", ["NeuN", "GFP", "DAPI"])[2]
        with patch.object(segmentation, "_channel_answer", return_value=[swapped]):
            self.assertEqual(self.run_segmentation(INTERACTIVE_CHANNEL_CHECK=True), 0)
        sample = self.run / swapped
        self.assertEqual(tifffile.imread(sample / f"{swapped}_split_ch0.tif")[0, 0], 3)
        label = next(sample.glob("*_predict_original_ch0_*.tif"))
        self.assertEqual(tifffile.imread(label)[0, 0], 3)
        with patch.object(segmentation, "_channel_answer") as prompt:
            self.assertEqual(self.run_segmentation(RESUME=True, INTERACTIVE_CHANNEL_CHECK=True), 0)
        prompt.assert_not_called()
        self.assertTrue(next(s for s in read_channel_report(self.run)["samples"]
                             if s["sample"] == swapped)["confirmed"])

    def test_tied_counts_require_a_reference_before_loading_model(self):
        self.image("three", ["DAPI", "GFP", "NeuN"])
        self.image("four", ["DAPI", "GFP", "NeuN", "extra"])
        with patch.multiple(segmentation, **self.settings), \
                patch.object(segmentation, "load_microsam_model") as load:
            with self.assertRaisesRegex(ValueError, "layouts are tied"):
                segmentation.main()
        load.assert_not_called()
        with patch.object(segmentation, "_channel_answer", return_value=0) as prompt:
            self.assertEqual(self.run_segmentation(INTERACTIVE_CHANNEL_CHECK=True), 0)
        self.assertEqual(prompt.call_args.args[0]["kind"], "reference")
        self.assertEqual(read_channel_report(self.run)["reference"][0], 3)
