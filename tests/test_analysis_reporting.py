"""Synthetic checks for analysis outcomes and batch reporting."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import tifffile

from cellmatchr import analysis
from cellmatchr.analysis_inputs import import_project_run
from cellmatchr.analysis_measurements import measurement
from cellmatchr.launcher import CellMatchrLauncher, GREEN, YELLOW
from cellmatchr.validation_state import save_edited_mask, save_review_decision


class AnalysisReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.seg_root = self.root / "Segmentation"
        self.out_root = self.root / "Analysis"
        self.seg_root.mkdir()
        self.out_root.mkdir()

        settings = {
            "MICROSAM_OUTPUT_ROOT": str(self.seg_root),
            "ANALYSIS_OUTPUT_ROOT": str(self.out_root),
            "COI_CHANNEL": 1,
            "PM_CHANNEL": 3,
            "COLOCALIZE": True,
            "ROI_MASK_FOLDER": "",
            "ROI_MASK_CHOICES": {},
            "SAVE_QC_PNG": False,
            "ANALYSIS_SUBFOLDER_NAME": "analysis_results",
            "APPLY_PARTIAL_VALIDATION": False,
        }
        for key, value in settings.items():
            patcher = patch.object(analysis, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_report_notice_waits_for_a_segmentation_run(self):
        launcher = object.__new__(CellMatchrLauncher)
        launcher.config = {"project_output_folder": str(self.root)}
        launcher._ana_input_var = Mock()
        launcher._ana_report_notice = Mock()
        launcher._ana_status = Mock()
        launcher._ana_ready_reports = {self.out_root}
        (self.out_root / "analysis_report.html").touch()

        launcher._ana_input_var.get.return_value = ""
        launcher._refresh_analysis_report_notice()
        launcher._ana_report_notice.pack_forget.assert_called_once()
        launcher._ana_report_notice.pack.assert_not_called()

        launcher._ana_input_var.get.return_value = "Segmentation"
        launcher._refresh_analysis_report_notice()
        launcher._ana_report_notice.pack.assert_called_once()

    def make_sample(self, name, *, missing=(), shape_mismatch=False):
        sample = self.seg_root / name
        sample.mkdir()
        for ch in (1, 3):
            raw_name = f"{name}_split_ch{ch}.tif"
            mask_name = f"{name}_predict_original_ch{ch}_local_bg_subtract_tile2048.tif"
            raw = np.full((8, 8), 100 + ch, dtype=np.uint16)
            labels = np.zeros((7, 7) if (shape_mismatch and ch == 3) else (8, 8),
                              dtype=np.uint16)
            labels[2:5, 2:5] = 1
            if (ch, "raw") not in missing:
                tifffile.imwrite(sample / raw_name, raw)
            if (ch, "mask") not in missing:
                tifffile.imwrite(sample / mask_name, labels)
        return sample

    def run_analysis(self, **options):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis.main(**options)
        workbook = self.out_root / "combined_analysis_summary.xlsx"
        report = self.out_root / "analysis_run_summary.json"
        self.assertTrue(workbook.is_file())
        self.assertTrue(report.is_file())
        return pd.read_excel(workbook), json.loads(report.read_text()), output.getvalue()

    def test_mixed_valid_and_missing_channel_keeps_numeric_cells_blank(self):
        good = self.make_sample("good")
        missing = self.make_sample("missing_ch3", missing={(3, "mask")})

        table, report, output = self.run_analysis()
        rows = table.set_index("project_name")
        self.assertEqual(set(rows.index), {"good", "missing_ch3"})
        self.assertEqual(rows.loc["good", "analysis_status"], "analyzed")
        self.assertEqual(rows.loc["missing_ch3", "analysis_status"],
                         "skipped_missing_channel")
        self.assertIn("3", str(rows.loc["missing_ch3", "missing_channels"]))
        self.assertTrue(pd.isna(rows.loc["missing_ch3", "channel_1_total_count"]))
        self.assertTrue(pd.isna(rows.loc["missing_ch3", "channel_3_total_count"]))
        self.assertEqual(report["total_samples"], 2)
        self.assertEqual(report["analyzed"], 1)
        self.assertEqual(report["skipped_missing_channel"], 1)
        self.assertEqual(report["errors"], 0)
        self.assertEqual(report["status"], "complete_with_warnings")
        self.assertIn("1 analyzed", output)
        self.assertIn("1 skipped", output)
        self.assertIn("0 errors", output)
        self.assertTrue((good / "analysis_results" / "good_summary.csv").is_file())
        self.assertFalse((missing / "analysis_results" / "missing_ch3_summary.csv").exists())

    def test_zero_iou_reports_and_match_csvs_remain_readable(self):
        weak = self.make_sample("below_threshold")
        disjoint = self.make_sample("no_overlap")
        self.make_sample("accepted")
        self.make_sample("skipped", missing={(3, "mask")})
        for sample, offset in ((weak, 4), (disjoint, 5)):
            labels = np.zeros((8, 8), dtype=np.uint16)
            labels[offset:offset + 3, offset:offset + 3] = 1
            tifffile.imwrite(next(sample.glob("*_predict_original_ch3*.tif")), labels)

        with patch.object(analysis, "IOU_THRESHOLD", 0.35):
            table, report, output = self.run_analysis()
        rows = table.set_index("project_name")
        self.assertEqual(rows["iou_result"].to_dict(), {
            "accepted": "Matches found", "below_threshold": "No IoU found",
            "no_overlap": "No IoU found", "skipped": "Not evaluated",
        })
        self.assertEqual(rows.loc["accepted", "channel_1_colocalized_whole_image"], 1)
        self.assertTrue(pd.isna(rows.loc["skipped", "channel_1_colocalized_whole_image"]))
        for sample in (weak, disjoint):
            exports = sample / "analysis_results"
            self.assertEqual(rows.loc[sample.name, "channel_1_colocalized_whole_image"], 0)
            summary = pd.read_csv(exports / f"{sample.name}_summary.csv")
            self.assertEqual(summary.loc[0, "iou_result"], "No IoU found")
            for source, target in ((1, 3), (3, 1)):
                matches = pd.read_csv(exports / f"{sample.name}_channel_{source}_to_channel_{target}_matches.csv")
                self.assertTrue(matches.empty)
                self.assertEqual(list(matches.columns), [
                    f"channel_{source}_label", f"channel_{target}_label", "intersection",
                    f"channel_{source}_area", f"channel_{target}_area", "union", "iou",
                    "match_rank", "channel_1_inside_roi", "channel_3_inside_roi",
                    "channel_1_decision", "channel_3_decision",
                ])
        candidates = pd.read_csv(weak / "analysis_results" /
                                 "below_threshold_channel_1_to_channel_3_iou_candidates.csv")
        self.assertEqual(len(candidates), 1)
        self.assertLess(candidates["iou"].iloc[0], 0.35)
        self.assertEqual(report["iou_no_match_samples"], ["below_threshold", "no_overlap"])
        self.assertIn("No IoU found", output)
        self.assertIn("No IoU found", Path(report["report_path"]).read_text())

    def test_roi_export_distinguishes_zero_counts_and_undefined_statistics(self):
        no_objects = self.make_sample("no_objects")
        no_matches = self.make_sample("no_matches")
        self.make_sample("outside_roi")
        self.make_sample("matched")
        self.make_sample("missing_roi")
        self.make_sample("missing_channel", missing={(3, "mask")})
        blank = np.zeros((8, 8), np.uint16)
        tifffile.imwrite(next(no_objects.glob("*_predict_original_ch1*.tif")), blank)
        separate = blank.copy()
        separate[5:8, 5:8] = 1
        tifffile.imwrite(next(no_matches.glob("*_predict_original_ch3*.tif")), separate)
        masks = self.root / "masks"
        masks.mkdir()
        for sample in ("no_objects", "no_matches", "matched", "missing_channel"):
            tifffile.imwrite(masks / f"{sample}.tif", np.ones((8, 8), np.uint8))
        corner = np.zeros((8, 8), np.uint8)
        corner[0, 0] = 1
        tifffile.imwrite(masks / "outside_roi.tif", corner)
        analysis.ROI_MASK_FOLDER = str(masks)

        table, report, _ = self.run_analysis()
        rows = table.set_index("project_name")
        columns = [
            "channel_1_roi_count", "channel_3_roi_count",
            "channel_1_colocalized_in_roi", "channel_3_colocalized_in_roi",
            "channel_1_percent_colocalized_in_roi", "channel_3_percent_colocalized_in_roi",
            "channel_1_roi_average_intensity", "channel_3_roi_average_intensity",
        ]
        for sample, expected in (
            ("no_objects", [0, 1, 0, 0, np.nan, 0, np.nan, 103]),
            ("no_matches", [1, 1, 0, 0, 0, 0, 101, 103]),
            ("outside_roi", [0, 0, 0, 0, np.nan, np.nan, np.nan, np.nan]),
            ("matched", [1, 1, 1, 1, 1, 1, 101, 103]),
            ("missing_roi", [np.nan] * 8),
            ("missing_channel", [np.nan] * 8),
        ):
            with self.subTest(sample=sample):
                np.testing.assert_allclose(rows.loc[sample, columns].to_numpy(dtype=float), expected)
        self.assertEqual(rows.loc["outside_roi", "channel_1_colocalized_whole_image"], 1)
        self.assertIn("percentages require a nonzero denominator", Path(report["report_path"]).read_text())

    def test_distinct_names_and_ambiguous_legacy_masks_do_not_take_first_match(self):
        self.assertEqual(analysis.normalize_name_for_matching("Mouse1_mask_FULLRES.tif"), "mouse1_mask")
        self.make_sample("Mouse1")
        self.make_sample("Animal2")
        masks = self.root / "masks"
        masks.mkdir()
        values = np.ones((8, 8), np.uint8)
        for name in ("Mouse10.tif", "Animal2.tif", "Animal2_mask_overview.tiff"):
            tifffile.imwrite(masks / name, values)
        analysis.ROI_MASK_FOLDER = str(masks)
        table, _, log = self.run_analysis()
        rows = table.set_index("project_name")
        self.assertTrue(rows["roi_mask_file"].isna().all())
        self.assertTrue(rows["roi_area_pixels"].isna().all())
        self.assertTrue((rows["channel_1_total_count"] == 1).all())
        self.assertIn("ROI mask for Animal2 needs confirmation", log)

        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.root = None
        launcher.config = {"ana_roi_mask_folder": str(masks)}
        with patch("cellmatchr.launcher._ROIMaskChoiceDialog",
                   return_value=SimpleNamespace(result="Animal2.tif")) as chooser:
            self.assertTrue(launcher._confirm_legacy_roi_matches(str(self.seg_root)))
        chooser.assert_called_once()
        path = self.root / "config.json"
        path.write_text(json.dumps({
            **launcher.config, "ana_microsam_output_root": str(self.seg_root)}))
        analysis._apply_config(str(path))
        self.assertEqual(analysis.find_roi_mask_for_project("Animal2", str(masks)),
                         str(masks / "Animal2.tif"))
        self.assertIsNone(analysis.find_roi_mask_for_project("Mouse1", str(masks)))

    def test_full_resolution_drawn_mask_pairs_without_a_resolution_prompt(self):
        name = "scan_slice01_roi01_FULLRES_cortex"
        sample = self.make_sample(name)
        masks = self.root / "VSI_Converted_TIFF" / "DONOTDELETE-MASK_FOR_VSI"
        masks.mkdir(parents=True)
        native = masks / "scan_slice01_roi01_cortex_mask_fullres.tif"
        expected = np.eye(8, dtype=bool)
        tifffile.imwrite(native, expected.astype(np.uint8) * 255)
        tifffile.imwrite(masks / "scan_slice01_roi01_cortex_mask_overview.tif", np.ones((2, 4), np.uint8))
        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.root = None
        analysis.ROI_MASK_FOLDER = str(masks)
        for mode in ("auto", "roi"):
            launcher.config = {"ana_roi_mask_folder": str(masks), "ana_region_mode": mode}
            with patch("cellmatchr.launcher._ROIMaskChoiceDialog") as chooser:
                self.assertTrue(launcher._confirm_legacy_roi_matches(str(self.seg_root)))
                chooser.assert_not_called()
            summary = {}
            with patch.object(analysis, "REGION_MODE", mode):
                boundary, tissue = analysis._measurement_regions(str(sample), name, (8, 8), True, summary)
            np.testing.assert_array_equal(boundary, expected)
            self.assertIsNone(tissue)
            self.assertEqual(summary["roi_mask_file"], native.name)
            self.assertEqual(summary["roi_area_pixels"], 8)

    def test_slide_positions_in_objects_iou_imports_and_whole_image(self):
        name = "scan_slice02_roi01_FULLRES_cortex"
        sample = self.make_sample(name)
        converter = self.root / "VSI_Converted_TIFF"
        masks = converter / "DONOTDELETE-MASK_FOR_VSI"
        masks.mkdir(parents=True)
        mask = masks / "scan_slice02_roi01_cortex_mask_fullres.tif"
        tifffile.imwrite(mask, np.uint8(np.indices((8, 8))[1] < 4))
        # Pre-existing exports use overview vertices. These round outwards to
        # the full-resolution inclusive box X=3..10, Y=8..15.
        metadata = converter / "intermediate_files"
        metadata.mkdir()
        (metadata / "scan_slice02_overview_meta.json").write_text(json.dumps({
            "scale_overview_per_full": 0.6, "overview_size_wh": [12, 12], "full_size_wh": [20, 20],
        }))
        geo = masks / "scan_slice02_roi01_cortex_overview.geojson"
        geo.write_text(json.dumps({"features": [{
            "properties": {"vsi_base": "scan", "slice_one_indexed": 2},
            "geometry": {"coordinates": [[[2.5, 5.2], [5.8, 5.2], [4, 8.4], [2.5, 5.2]]]},
        }]}))
        metrics = ["centroid", "center_of_mass", "bounds"]
        plan = [measurement(op, channels, 1, metrics) for op, channels in (
            ("channel", (1,)), ("intersection", (1, 3)), ("union", (1, 3)))]
        iou = [{"channels": [1, 3], "threshold": 0.35, "metrics": metrics, "intensity_channels": [1]}]
        with patch.multiple(analysis, MEASUREMENT_PLAN=[p.config() for p in plan], IOU_REPORT=iou,
                            REGION_MODE="roi"):
            table, status, output = self.run_analysis(measurement_output=True)
        self.assertEqual(status["analyzed"], 1, output)
        row = table.iloc[0]
        self.assertEqual((row.slide_origin_x, row.slide_origin_y), (3, 8))
        self.assertEqual(row.channel_1_roi_intensity_ch1_average_slide_centroid_x, 5.5)
        objects = pd.read_csv(self.out_root / row.individual_objects_file)
        self.assertEqual(len(objects), 3)
        for obj in objects.itertuples():
            self.assertEqual((obj.centroid_x, obj.centroid_y), (2.5, 3))
            self.assertEqual((obj.slide_centroid_x, obj.slide_centroid_y), (5.5, 11))
            self.assertEqual((obj.slide_center_of_mass_x, obj.slide_center_of_mass_y), (5.5, 11))
            self.assertEqual((obj.slide_left_x, obj.slide_top_y, obj.width_px, obj.height_px), (5, 10, 2, 3))
        pair = pd.read_csv(self.out_root / row.iou_ch1_ch3_matched_objects_file).iloc[0]
        self.assertEqual(pair.ch1_matched_slide_centroid_x, 5.5)
        self.assertEqual(pair.ch3_matched_slide_center_of_mass_y_ch1, 11)

        imported = import_project_run(self.root, self.seg_root, "Snapshot")
        copy = self.root / "Analysis_Inputs" / imported["folder"] / "Segmentation" / name
        mask.unlink()
        with patch.object(analysis, "REGION_MODE", "whole"):
            whole = analysis.analyze_measurements(str(sample), plan).iloc[0]
            self.assertEqual(whole.channel_1_roi_intensity_ch1_average_slide_centroid_x, 6)
            geo.write_text(json.dumps({"features": [{"properties": {"fullres_crop_xywh": [5, 1, 7, 8]}}]}))
            unavailable = analysis.analyze_measurements(str(sample), plan).iloc[0]
            self.assertIn("Unavailable", unavailable.slide_coordinate_status)
            self.assertTrue(pd.isna(unavailable.channel_1_roi_intensity_ch1_average_slide_centroid_x))
            self.assertEqual(unavailable.channel_1_roi_intensity_ch1_average_centroid_x, 3)
        geo.unlink()
        snapshot = analysis.analyze_measurements(str(copy), plan, primary_input=False).iloc[0]
        self.assertEqual(snapshot.channel_1_roi_intensity_ch1_average_slide_centroid_x, 5.5)

    def test_legacy_centroids_and_ambiguous_converter_runs(self):
        name = "scan_slice02_roi01_FULLRES_cortex"
        sample = self.make_sample(name)
        for index in (1, 2):
            folder = self.root / f"VSI_Converted_TIFF_{index}" / "DONOTDELETE-MASK_FOR_VSI"
            folder.mkdir(parents=True)
            (folder / "scan_slice02_roi01_cortex_overview.geojson").write_text(json.dumps({
                "features": [{"properties": {"fullres_crop_xywh": [10 * index, 40, 8, 8]}}]}))
        path = sample / "analysis_results" / f"{name}_channel_1_object_table.csv"
        self.run_analysis(legacy_output=True)
        row = pd.read_csv(path).iloc[0]
        self.assertTrue(pd.isna(row.slide_centroid_x))
        self.assertEqual(row.centroid_x, 3)
        (self.seg_root / "_run_progress.json").write_text(json.dumps({
            "input_sources": {"converter_run": "VSI_Converted_TIFF_2"}}))
        with patch.object(analysis, "COLOCALIZE", False):
            self.run_analysis(legacy_output=True)
        row = pd.read_csv(path).iloc[0]
        self.assertEqual((row.slide_centroid_x, row.slide_centroid_y), (23, 43))

    def test_mismatched_tiff_requires_alignment_and_never_stretches_automatically(self):
        self.make_sample("sample")
        masks = self.root / "masks"
        masks.mkdir()
        mask = np.zeros((4, 4), np.uint8)
        mask[1, 1] = 255
        tifffile.imwrite(masks / "sample.tif", mask)
        analysis.ROI_MASK_FOLDER = str(masks)
        table, _, log = self.run_analysis()
        self.assertTrue(table["roi_area_pixels"].isna().all())
        self.assertEqual(table["channel_1_total_count"].iloc[0], 1)
        self.assertIn("ROI mask dimensions (4, 4) differ from image (8, 8)", log)

    def test_roi_preflight_accepts_matching_grid_and_requires_decision_for_mismatch(self):
        from cellmatchr.roi_mask_matching import roi_choice_record

        self.make_sample("same")
        different = self.make_sample("different")
        masks = self.root / "masks"
        masks.mkdir()
        tifffile.imwrite(masks / "same.tif", np.eye(8, dtype=np.uint8))
        mask_path = masks / "different.tif"
        small = np.zeros((4, 4), np.uint8)
        small[1, 1] = 255
        tifffile.imwrite(mask_path, small)
        selected = roi_choice_record(mask_path, different / "different_split_ch1.tif",
                                     (8, 8), "fit_image")
        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.root = None
        launcher.config = {"ana_roi_mask_folder": str(masks)}
        with patch("cellmatchr.launcher._ROIMaskChoiceDialog",
                   return_value=SimpleNamespace(result=selected)) as chooser:
            self.assertTrue(launcher._confirm_legacy_roi_matches(str(self.seg_root)))
            self.assertTrue(launcher._confirm_legacy_roi_matches(str(self.seg_root)))
        chooser.assert_called_once()
        self.assertEqual(chooser.call_args.args[1], "different")
        self.assertEqual(chooser.call_args.kwargs["target_shape"], (8, 8))
        settings = self.root / "config.json"
        settings.write_text(json.dumps({
            **launcher.config, "ana_microsam_output_root": str(self.seg_root)}))
        analysis._apply_config(str(settings))
        table, _, log = self.run_analysis()
        self.assertEqual(table.set_index("project_name")["roi_area_pixels"].to_dict(),
                         {"different": 4, "same": 8})
        self.assertIn("pixel dimensions match", log)

        # Even a replacement with the correct dimensions needs a fresh decision
        # if this sample previously had a reviewed transform.
        tifffile.imwrite(mask_path, np.ones((8, 8), np.uint8))
        table, _, log = self.run_analysis()
        self.assertTrue(pd.isna(table.set_index("project_name").at["different", "roi_area_pixels"]))
        self.assertIn("has changed since alignment review", log)

    def test_roi_preflight_can_use_whole_image_or_import_another_mask(self):
        from cellmatchr.roi_mask_matching import roi_choice_record

        sample = self.make_sample("sample")
        masks = self.root / "masks"
        masks.mkdir()
        tifffile.imwrite(masks / "sample.tif", np.ones((4, 4), np.uint8))
        replacement = self.root / "replacement.tiff"
        tifffile.imwrite(replacement, np.eye(8, dtype=np.uint8))
        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.root = None
        launcher.config = {"ana_roi_mask_folder": str(masks)}
        config_file = self.root / "config.json"

        for choice, expected in (("", None), (roi_choice_record(
            replacement, sample / "sample_split_ch1.tif", (8, 8), "pixel"), 8)):
            with self.subTest(choice=choice), patch("cellmatchr.launcher._ROIMaskChoiceDialog",
                                                   return_value=SimpleNamespace(result=choice)):
                self.assertTrue(launcher._confirm_legacy_roi_matches(str(self.seg_root), review=True))
                config_file.write_text(json.dumps({
                    **launcher.config, "ana_microsam_output_root": str(self.seg_root)}))
                analysis._apply_config(str(config_file))
                table, _, _ = self.run_analysis()
                area = table["roi_area_pixels"].iloc[0]
                if expected is None:
                    self.assertTrue(pd.isna(area))
                    self.assertEqual(table["channel_1_total_count"].iloc[0], 1)
                else:
                    self.assertEqual(area, expected)
                    self.assertEqual(table["roi_mask_file"].iloc[0], replacement.name)

    def test_measurements_use_preserved_split_pixels(self):
        from cellmatchr.segmentation import save_raw_split_tiffs

        analysis.COLOCALIZE = False
        for name, values in (
            ("signed", np.array([-200, -100, -30], dtype=np.int16)),
            ("fractional", np.array([-1.25, 0.875, 65536.25], dtype=np.float32)),
            ("high_range", np.array([65536, 120000, 800000], dtype=np.uint32)),
        ):
            sample = self.make_sample(name)
            raw = np.zeros((2, 8, 8), dtype=values.dtype)
            raw[1, 2:5, 2:5] = values
            source = self.root / f"{name}.tif"
            tifffile.imwrite(source, raw, photometric="minisblack", metadata={"axes": "CYX"})
            save_raw_split_tiffs(str(source), str(sample), name)

        table, _, _ = self.run_analysis()
        self.assertEqual(table.set_index("project_name")["channel_1_average_intensity"].to_dict(),
                         {"signed": -110.0, "fractional": 21845.29, "high_range": 328512.0})
        objects = pd.read_csv(self.seg_root / "fractional" / "analysis_results"
                              / "fractional_channel_1_object_table.csv")
        self.assertAlmostEqual(objects.loc[0, "mean_intensity"], 65535.875 / 3, places=2)

    def test_all_missing_channels_preserves_summary_schema(self):
        self.make_sample("missing_mask", missing={(3, "mask")})
        self.make_sample("missing_raw", missing={(1, "raw")})

        table, report, output = self.run_analysis()
        self.assertEqual(set(table["analysis_status"]), {"skipped_missing_channel"})
        for column in ("channel_1_total_count", "channel_3_total_count",
                       "channel_1_percent_colocalized_whole_image",
                       "channel_3_percent_colocalized_whole_image"):
            self.assertIn(column, table.columns)
            self.assertTrue(table[column].isna().all(), column)
        self.assertEqual(report["total_samples"], 2)
        self.assertEqual(report["analyzed"], 0)
        self.assertEqual(report["skipped_missing_channel"], 2)
        self.assertEqual(report["errors"], 0)
        self.assertIn("2 skipped", output)

    def test_brightfield_measures_channel_zero_even_with_stale_colocalization(self):
        normal = self.make_sample("brightfield", missing={(3, "mask"), (3, "raw")})
        empty = self.make_sample("empty", missing={(3, "mask"), (3, "raw")})
        for sample in (normal, empty):
            for path in sample.glob("*.tif"):
                path.rename(path.with_name(path.name.replace("ch1", "ch0")))
        tifffile.imwrite(next(empty.glob("*predict*.tif")), np.zeros((8, 8), np.uint16))
        masks = self.root / "masks"
        masks.mkdir()
        for sample in (normal, empty):
            tifffile.imwrite(masks / f"{sample.name}.tif", np.ones((8, 8), np.uint8))
        (self.seg_root / "_run_progress.json").write_text(json.dumps({
            "channels": [0], "run_identity": {"slide_signal_type": "brightfield"}}))
        settings = self.root / "analysis.json"
        settings.write_text(json.dumps({
            "ana_microsam_output_root": str(self.seg_root), "ana_roi_mask_folder": str(masks),
            "ana_red_channel": "3", "ana_pv_channel": "3", "ana_coloc_enabled": True}))
        analysis._apply_config(str(settings))
        table, report, console = self.run_analysis()
        self.assertEqual(table["channel_0_total_count"].tolist(), [1, 0])
        self.assertEqual(table["channel_0_roi_count"].tolist(), [1, 0])
        self.assertNotIn("protein_marker_channel", table)
        self.assertNotIn("channel_0_colocalized_whole_image", table)
        self.assertEqual((report["analyzed"], report["errors"]), (2, 0))
        self.assertIn("Single-channel analysis on channel 0", console)

    def test_counts_only_iou_keeps_decisions_without_any_measurement_rows(self):
        sample = self.make_sample("pair")
        review = sample / "ROI Validation Results"
        review.mkdir()
        (review / "roi_verification_results_ch1.tsv").write_text("ROI_ID\tDecision\n1\t001\n")
        iou = [{"channels": [1, 3], "threshold": .35, "metrics": []}]
        with patch.multiple(analysis, MEASUREMENT_PLAN=[], IOU_REPORT=iou):
            table, _, _ = self.run_analysis(measurement_output=True)
        self.assertEqual(table.loc[0, "channel_1_custom_001_count"], 1)
        self.assertEqual(table.loc[0, "channel_3_unlabeled_count"], 1)
        pair = pd.read_csv(sample / "analysis_results" / "pair_iou_ch1_ch3_matches.csv", dtype=str).iloc[0]
        self.assertEqual((pair.ch1_decision, pair.ch3_decision), ("001", "Unlabeled"))

    def test_legacy_batch_keeps_review_labels_in_object_and_match_files(self):
        sample = self.make_sample("sample")
        other = self.make_sample("unreviewed")
        review = sample / "ROI Validation Results"
        review.mkdir()
        for channel, decision in ((1, "DIM"), (3, "MAYBE")):
            (review / f"roi_verification_results_ch{channel}.tsv").write_text(
                f"ROI_ID\tDecision\n1\t{decision}\n")
        table, _, _ = self.run_analysis(legacy_output=True, use_saved_reviews=True)
        counts = table.set_index("project_name")
        self.assertEqual(counts.loc["sample", "channel_1_custom_DIM_whole_image"], 1)
        self.assertEqual(counts.loc["unreviewed", "channel_1_custom_DIM_whole_image"], 0)
        output = sample / "analysis_results"
        for channel, decision in ((1, "DIM"), (3, "MAYBE")):
            objects = pd.read_csv(output / f"sample_channel_{channel}_object_table.csv")
            self.assertEqual(objects.decision.tolist(), [decision])
        for path in output.glob("*_to_*.csv"):
            pair = pd.read_csv(path).iloc[0]
            self.assertEqual((pair.channel_1_decision, pair.channel_3_decision), ("DIM", "MAYBE"))
        unreviewed = pd.read_csv(other / "analysis_results" / "unreviewed_channel_1_object_table.csv")
        self.assertEqual(unreviewed.decision.tolist(), ["Unlabeled"])

    def test_skipped_sample_does_not_change_legacy_validation_gate(self):
        good = self.make_sample("good")
        self.make_sample("missing_ch3", missing={(3, "mask")})
        val_dir = good / "ROI Validation Results"
        val_dir.mkdir()
        (val_dir / "roi_verification_results_ch1.tsv").write_text(
            "ROI_ID\tDecision\tNote\n1\tARTIFACT\t\n"
        )
        (val_dir / "_validation_complete_ch1").write_text("done")

        table, _, _ = self.run_analysis()
        good_row = table.set_index("project_name").loc["good"]
        self.assertEqual(good_row["channel_1_total_count"], 1)
        self.assertEqual(good_row["channel_1_validation_status"], "partial_skipped")

    def test_other_sample_error_is_logged_with_traceback_and_path(self):
        self.make_sample("good")
        broken = self.make_sample("bad_shape", shape_mismatch=True)

        table, report, output = self.run_analysis()
        rows = table.set_index("project_name")
        self.assertEqual(rows.loc["good", "analysis_status"], "analyzed")
        self.assertEqual(rows.loc["bad_shape", "analysis_status"], "error")
        self.assertEqual(report["analyzed"], 1)
        self.assertEqual(report["skipped_missing_channel"], 0)
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["status"], "complete_with_warnings")
        self.assertIn("1 error", output)
        log_path = self.out_root / "analysis_errors.log"
        self.assertTrue(log_path.is_file())
        log = log_path.read_text()
        self.assertIn(str(broken), log)
        self.assertIn("ValueError", log)
        self.assertIn("Traceback", log)
        self.assertEqual(Path(report["report_path"]), log_path)

    def test_existing_config_keys_still_run_without_migration(self):
        self.make_sample("legacy_sample")
        config_path = self.root / "legacy_config.json"
        config_path.write_text(json.dumps({
            "ana_microsam_output_root": str(self.seg_root),
            "output_root_folder": str(self.out_root),
            "ana_red_channel": "1",
            "ana_pv_channel": "3",
            "ana_save_qc": False,
        }))

        analysis._apply_config(str(config_path))
        table, report, _ = self.run_analysis()
        self.assertEqual(table.loc[0, "project_name"], "legacy_sample")
        self.assertEqual(table.loc[0, "analysis_status"], "analyzed")
        self.assertEqual(report["analyzed"], 1)
        self.assertEqual(report["skipped_missing_channel"], 0)
        self.assertEqual(report["errors"], 0)

    def test_legacy_project_files_remain_unchanged_and_validation_applies(self):
        sample = self.make_sample("legacy")
        val_dir = sample / "ROI Validation Results"
        val_dir.mkdir()
        tsv = val_dir / "roi_verification_results.tsv"
        tsv.write_text("ROI_ID\tDecision\tNote\n1\tARTIFACT\told decision\n")
        marker = val_dir / "_validation_complete"
        marker.write_text("done")
        source_files = [*sample.glob("*.tif"), tsv, marker]
        before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        }

        table, report, _ = self.run_analysis()

        self.assertEqual(table.loc[0, "analysis_status"], "analyzed")
        self.assertEqual(table.loc[0, "channel_1_total_count"], 0)
        self.assertEqual(table.loc[0, "channel_3_total_count"], 0)
        self.assertEqual(report["segmentation_input"], str(self.seg_root))
        self.assertEqual(before, {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        })

    def test_changed_validation_is_excluded_until_focused_review_finishes(self):
        sample = self.make_sample("edited")
        mask = next(sample.glob("*_predict_original_ch1_*.tif"))
        old = tifffile.imread(mask)
        changed = old.copy()
        changed[2, 2] = 2  # new cell changes the previously validated cell
        val_dir = sample / "ROI Validation Results"
        val_dir.mkdir()
        (val_dir / "roi_verification_results_ch1.tsv").write_text(
            "ROI_ID\tDecision\tNote\n1\tARTIFACT\told\n"
        )
        (val_dir / "_validation_complete_ch1").write_text("done")
        save_edited_mask(str(mask), 1, old, changed)

        before_review, _, _ = self.run_analysis()
        self.assertEqual(before_review.loc[0, "channel_1_total_count"], 2)
        self.assertEqual(before_review.loc[0, "channel_1_validation_status"],
                         "partial_skipped")

        with patch.object(analysis, "APPLY_PARTIAL_VALIDATION", True):
            partial, _, _ = self.run_analysis()
        self.assertEqual(partial.loc[0, "channel_1_total_count"], 2)
        automatic, _, _ = self.run_analysis(use_saved_reviews=True)
        self.assertEqual(automatic.loc[0, "channel_1_total_count"], 2)
        self.assertEqual(automatic.loc[0, "channel_1_validation_status"],
                         "validation_review_required")

        save_review_decision(str(sample), 1, str(mask), 1, "ARTIFACT", "rechecked")
        save_review_decision(str(sample), 1, str(mask), 2, "YES", "new cell")
        after_review, _, _ = self.run_analysis()
        self.assertEqual(after_review.loc[0, "channel_1_total_count"], 1)
        self.assertEqual(after_review.loc[0, "channel_1_validation_status"],
                         "complete")

    def test_app_uses_saved_bulk_edits_and_partial_object_reviews_per_image(self):
        self.make_sample("unreviewed")
        for name in ("bulk_only", "both"):
            sample = self.make_sample(name)
            mask = next(sample.glob("*_predict_original_ch1_*.tif"))
            old = tifffile.imread(mask)
            edited = old.copy()
            edited[6:8, 6:8] = 2
            save_edited_mask(str(mask), 1, old, edited)

        for name, channel in (("both", 1), ("objects_only", 3)):
            sample = self.seg_root / name if name == "both" else self.make_sample(name)
            val_dir = sample / "ROI Validation Results"
            val_dir.mkdir(exist_ok=True)
            (val_dir / f"roi_verification_results_ch{channel}.tsv").write_text(
                "ROI_ID\tDecision\tNote\n1\tARTIFACT\t\n"
            )

        legacy, _, _ = self.run_analysis()
        self.assertEqual(legacy.set_index("project_name").loc["both", "channel_1_total_count"], 2)
        automatic, _, _ = self.run_analysis(use_saved_reviews=True)
        rows = automatic.set_index("project_name")
        self.assertEqual(rows.loc["unreviewed", "channel_1_total_count"], 1)
        self.assertEqual(rows.loc["unreviewed", "channel_1_validation_status"], "none")
        self.assertEqual(rows.loc["bulk_only", "channel_1_total_count"], 2)
        self.assertEqual(rows.loc["bulk_only", "channel_1_validation_status"], "none")
        self.assertEqual(rows.loc["objects_only", "channel_3_total_count"], 0)
        self.assertEqual(rows.loc["objects_only", "channel_1_total_count"], 1)
        self.assertEqual(rows.loc["both", "channel_1_total_count"], 1)
        self.assertEqual(rows.loc["both", "channel_1_validation_status"], "partial_applied")

    def test_app_does_not_guess_channel_of_incomplete_legacy_decisions(self):
        sample = self.make_sample("legacy")
        val_dir = sample / "ROI Validation Results"
        val_dir.mkdir()
        (val_dir / "roi_verification_results.tsv").write_text(
            "ROI_ID\tDecision\tNote\n1\tARTIFACT\t\n"
        )
        automatic, _, _ = self.run_analysis(use_saved_reviews=True)
        for channel in (1, 3):
            self.assertEqual(automatic.loc[0, f"channel_{channel}_total_count"], 1)
            self.assertEqual(automatic.loc[0, f"channel_{channel}_validation_status"],
                             "validation_review_required")

    def test_workbook_write_failure_is_reported_separately(self):
        self.make_sample("good")
        output = io.StringIO()
        with patch.object(analysis.pd, "ExcelWriter", side_effect=OSError("disk full")):
            with contextlib.redirect_stdout(output):
                analysis.main()

        report = json.loads(
            (self.out_root / "analysis_run_summary.json").read_text()
        )
        log = (self.out_root / "analysis_errors.log").read_text()
        self.assertEqual(report["analyzed"], 1)
        self.assertEqual(report["errors"], 0)
        self.assertFalse(report["workbook_written"])
        self.assertEqual(report["status"], "complete_with_warnings")
        self.assertIn("disk full", report["output_error"])
        self.assertIn("disk full", log)
        self.assertIn("Traceback", log)
        self.assertIn("analysis.py", log)
        self.assertIn("disk full", output.getvalue())

    def test_empty_segmentation_input_gets_explicit_report(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            analysis.main()

        self.assertFalse(
            (self.out_root / "combined_analysis_summary.xlsx").exists()
        )
        report = json.loads(
            (self.out_root / "analysis_run_summary.json").read_text()
        )
        log = (self.out_root / "analysis_errors.log").read_text()
        self.assertEqual(report["total_samples"], 0)
        self.assertEqual(report["analyzed"], 0)
        self.assertEqual(report["status"], "complete_with_warnings")
        self.assertIn("No project folders found", report["output_error"])
        self.assertIn("No project folders found", log)
        self.assertIn("0 analyzed", output.getvalue())
        self.assertIn("report:", output.getvalue())

    def test_launcher_status_supports_new_and_old_analysis_outputs(self):
        old_status, old_color = CellMatchrLauncher._analysis_run_status(
            str(self.out_root)
        )
        self.assertEqual(old_status, "Analysis complete.")
        self.assertEqual(old_color, GREEN)

        (self.out_root / "analysis_run_summary.json").write_text(json.dumps({
            "analyzed": 4,
            "skipped_missing_channel": 2,
            "errors": 1,
            "output_error": "",
        }))
        status, color = CellMatchrLauncher._analysis_run_status(
            str(self.out_root)
        )
        self.assertIn("4 analyzed", status)
        self.assertIn("2 skipped", status)
        self.assertIn("1 error", status)
        self.assertEqual(color, YELLOW)


if __name__ == "__main__":
    unittest.main()
