import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import load_workbook
import tifffile
from PIL import Image

from cellmatchr.analysis_inputs import image_channel_files, image_channels, import_external_images, import_project_run
from cellmatchr.analysis_report import CHANNEL_COLORS, IOU_COLORS, composite_preview
from cellmatchr.slide_roi_preview import DRAWN_MASK_NAME, slide_outline
from cellmatchr.training_gallery import split_previews


class AnalysisInputReportTests(unittest.TestCase):
    def test_brightfield_preview_uses_only_the_paired_colour_crop(self):
        with TemporaryDirectory() as temporary:
            project = Path(temporary)
            sample = project / "Segmentation" / "stain"
            sample.mkdir(parents=True)
            source = project / "VSI_Converted_TIFF" / "exports" / "stain.tif"
            source.parent.mkdir(parents=True)
            rgb = np.full((25, 33, 3), (160, 85, 40), dtype=np.uint8)
            tifffile.imwrite(source, rgb, photometric="rgb")
            files = {ch: sample / f"stain_split_ch{ch}.tif" for ch in range(3)}
            for path in files.values():
                tifffile.imwrite(path, np.arange(25 * 33, dtype=np.uint16).reshape(25, 33))
            record = {
                "run_identity": {"slide_signal_type": "brightfield"},
                "input_sources": {"converter_run": "VSI_Converted_TIFF",
                                  "samples": [{"sample_name": "stain", "path": source.name}],
                                  "files": [{"path": source.name, "size_bytes": source.stat().st_size}]},
            }
            progress = sample.parent / "_run_progress.json"
            progress.write_text(json.dumps(record))

            def previews():
                return list(split_previews(files, lambda: False, sample=sample,
                                           settings={"input_type": "vsi", "slide_signal_type": "brightfield"}))

            with patch("cellmatchr.training_gallery._small_array") as read:
                (channel, preview, error), = previews()
                read.assert_not_called()
            self.assertEqual((channel, preview.mode, error), (0, "RGB", ""))
            np.testing.assert_array_equal(np.asarray(preview), rgb)

            # A different run in the same project can still have independent channels.
            record["run_identity"]["slide_signal_type"] = "fluorescence"
            progress.write_text(json.dumps(record))
            self.assertEqual([(ch, im.mode) for ch, im, _ in previews()], [(0, "L"), (1, "L"), (2, "L")])

            record["run_identity"] = {"preprocess": "brightfield_invert"}
            progress.write_text(json.dumps(record))
            tifffile.imwrite(source, rgb.transpose(1, 0, 2), photometric="rgb")
            for missing in (False, True):
                with self.subTest(missing=missing):
                    if missing:
                        source.unlink()
                    (channel, preview, message), = previews()
                    self.assertEqual((channel, preview.mode), (0, "L"))
                    self.assertIn("grayscale", message)

    def test_inline_channel_preview_shares_size_and_reuses_the_cropped_outline(self):
        from cellmatchr.launcher import _ChannelPreview

        with TemporaryDirectory() as temporary:
            sample = Path(temporary)
            pixels = np.arange(400 * 560, dtype=np.uint16).reshape(400, 560)
            mask = np.zeros_like(pixels, dtype=np.uint8)
            mask[100:300, 140:420] = 1
            tifffile.imwrite(sample / DRAWN_MASK_NAME, mask)
            files = {ch: sample / f"test_split_ch{ch}.tif" for ch in (8, 0, 3)}
            for path in files.values():
                tifffile.imwrite(path, pixels)
            with patch("cellmatchr.slide_roi_preview.slide_outline", wraps=slide_outline) as outline:
                results = list(split_previews(files, lambda: False, size=_ChannelPreview.SIZE,
                                              sample=sample, primary=False))
                outline.assert_called_once()
            self.assertEqual([channel for channel, _, _ in results], [0, 3, 8])
            for _, preview, error in results:
                self.assertEqual(error, "")
                self.assertEqual(preview.size, (280, 200))
                self.assertEqual(preview.getpixel((70, 100)), (56, 228, 237))
                self.assertNotEqual(preview.getpixel((0, 100)), (56, 228, 237))

    def test_preview_is_lazy_and_uses_original_channel_ids_and_full_field(self):
        with TemporaryDirectory() as temporary:
            sample = Path(temporary)
            raw = np.arange(2400, dtype=np.uint16)[None, :].repeat(12, axis=0)
            (sample / "test_predict_original_ch3.tif").touch()
            (sample / "._test_split_ch2.tif").touch()
            for channel in (0, 3, 8):
                tifffile.imwrite(sample / f"test_split_ch{channel}.tif", raw)
            with patch("cellmatchr.training_gallery._small_array") as read:
                masks, files = image_channel_files(sample)
                self.assertEqual(image_channels(sample), ({3}, {0, 3, 8}))
                self.assertEqual(masks, {3})
                iterator = split_previews(dict(sorted(files.items())), lambda: stopped)
                read.assert_not_called()
            stopped = False
            channel, preview, error = next(iterator)
            self.assertEqual((channel, preview.size, error), (0, (1200, 6), ""))
            self.assertEqual((preview.getpixel((0, 0)), preview.getpixel((1199, 5))), (0, 255))
            stopped = True
            with patch("cellmatchr.training_gallery._small_array") as read:
                self.assertEqual(list(iterator), [])
                read.assert_not_called()

    def test_bad_or_duplicate_split_does_not_replace_other_channels(self):
        with TemporaryDirectory() as temporary:
            sample = Path(temporary)
            for name in ("a_split_ch1.tif", "b_split_ch1.tif", "bad_split_ch2.tif"):
                (sample / name).touch()
            tifffile.imwrite(sample / "good_split_ch5.tif", np.eye(32, dtype=np.uint8))
            _, files = image_channel_files(sample)
            results = {ch: (image, reason) for ch, image, reason in split_previews(files, lambda: False)}
            self.assertIn("Multiple images", results[1][1])
            self.assertIn("Preview unavailable", results[2][1])
            self.assertEqual(results[5][0].size, (32, 32))

    def test_imports_review_scope_iou_and_report_links(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "destination"
            source = root / "source" / "Segmentation"
            sample = source / "reviewed"
            review = sample / "ROI Validation Results"
            review.mkdir(parents=True)
            first = np.zeros((6, 6), np.uint16)
            second = np.zeros_like(first)
            first[1:4, 1:4] = 5
            first[5, 5] = 8
            second[1:4, 2:5] = 14
            raw = np.arange(36, dtype=np.uint16).reshape(6, 6)
            for ch, mask in ((1, first), (2, second)):
                tifffile.imwrite(sample / f"reviewed_predict_original_ch{ch}.tif", mask)
                tifffile.imwrite(sample / f"reviewed_split_ch{ch}.tif", raw)
                (review / f"_validation_complete_ch{ch}").touch()
            tifffile.imwrite(sample / "reviewed_split_ch3.tif", raw)
            imported = import_project_run(destination, source, "Reviewed source")

            original = root / "external.tif"
            mask = root / "binary.tif"
            tifffile.imwrite(original, raw)
            binary = np.zeros_like(raw)
            binary[0, 0] = binary[5, 5] = 255
            tifffile.imwrite(mask, binary)
            external = import_external_images(destination, [(original, mask, None)], binary=True, mask_channel=0)
            out = destination / "Analysis"
            settings = root / "config.json"
            config = {
                "project_output_folder": str(destination), "ana_imports": [imported, external],
                "ana_reviewed_only": True, "ana_measurement_output": True,
                "ana_iou_report": {"channels": [1, 2], "threshold": .35, "intensity": 3},
                "ana_subfolder_name": "analysis_results", "output_root_folder": str(out), "ana_save_qc": False,
            }
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"

            def analyze():
                settings.write_text(json.dumps(config))
                result = subprocess.run(
                    [sys.executable, str(script), "--config", str(settings), "--use-saved-reviews"],
                    check=True, text=True, capture_output=True)
                status = json.loads((out / "analysis_run_summary.json").read_text())
                self.assertTrue(status["workbook_written"], result.stdout)
                return status

            status = analyze()
            self.assertEqual((status["analyzed"], status["excluded_unreviewed"]), (1, 1))
            path = out / "combined_analysis_summary.xlsx"
            table = pd.read_excel(path).set_index("project_name")
            row = table.loc["reviewed"]
            self.assertEqual((row.iou_ch1_roi_count, row.iou_ch2_roi_count, row.iou_matched_pair_count), (2, 1, 1))
            self.assertEqual(row.iou_ch1_matched_mean_intensity_ch3, raw[1:4, 1:4].mean())
            matches = out / row.iou_matched_objects_file
            self.assertAlmostEqual(pd.read_csv(matches).loc[0, "iou"], .5)
            self.assertTrue((out / row.individual_objects_file).is_file())
            workbook = load_workbook(path)
            sheet = workbook["Summary"]
            self.assertTrue(sheet.cell(2, list(table.reset_index()).index("individual_objects_file") + 1).hyperlink)
            self.assertTrue((out / "project_analysis_summary.xlsx").is_file())
            self.assertIn("Individual-image analysis outputs are in the Segmentation folder",
                          (out / "analysis_report.html").read_text(encoding="utf-8"))
            self.assertTrue((out / "analysis_first_image.png").is_file())

            config["ana_reviewed_only"] = False
            status = analyze()
            self.assertEqual(status["analyzed"], 2)
            table = pd.read_excel(path).set_index("project_name")
            external_row = table.loc["external"]
            self.assertEqual(external_row.channel_0_roi_intensity_ch0_count, 2)
            self.assertIn("IoU report", external_row.unavailable_outputs)
            self.assertFalse((sample / "analysis_results").exists())

            config["ana_imports"] = [external]
            status = analyze()
            self.assertEqual(status["analyzed"], 1)
            self.assertNotIn("IoU 1 &amp; 2", (out / "analysis_report.html").read_text(encoding="utf-8"))
            self.assertNotIn("iou_matched_pair_count", pd.read_excel(path))

    def test_drawn_polygon_limits_all_measurements_and_multiple_iou_reports(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            run = project / "Segmentation"
            name = "Slide_slice01_roi01_FULLRES_test"
            sample = run / name
            sample.mkdir(parents=True)
            converter = project / "VSI_Converted_TIFF"
            masks = converter / "DONOTDELETE-MASK_FOR_VSI"
            masks.mkdir(parents=True)
            metadata = converter / "intermediate_files"
            metadata.mkdir()
            (run / "_run_progress.json").write_text(json.dumps(
                {"input_sources": {"converter_run": converter.name}}))
            (metadata / "Slide_slice01_overview_meta.json").write_text(json.dumps({
                "scale_overview_per_full": 1, "overview_size_wh": [8, 8], "full_size_wh": [8, 8],
            }))
            inside = np.indices((8, 8)).sum(axis=0) <= 7
            tifffile.imwrite(masks / "Slide_slice01_roi01_test_mask_overview.tif", inside.astype(np.uint8))
            (masks / "Slide_slice01_roi01_test_overview.geojson").write_text(json.dumps({
                "features": [{"properties": {"vsi_base": "Slide", "slice_one_indexed": 1},
                              "geometry": {"coordinates": [[[0, 0], [7, 0], [0, 7], [0, 0]]]}}],
            }))
            raw = np.arange(64, dtype=np.uint16).reshape((8, 8))
            for channel in range(4):
                tifffile.imwrite(sample / f"{name}_split_ch{channel}.tif", raw * (channel + 1))
                if channel:
                    labels = np.zeros((8, 8), np.uint16)
                    labels[1:3, 1:3] = 10 * channel
                    labels[7, 7] = 10 * channel + 1
                    if channel < 3:
                        labels[3:5, 3:5] = 10 * channel + 2
                    tifffile.imwrite(sample / f"{name}_predict_original_ch{channel}.tif", labels)
            out = project / "Analysis"
            cfg = project / "config.json"
            settings = {"project_output_folder": str(project), "ana_microsam_output_root": str(run),
                        "output_root_folder": str(out), "ana_measurement_output": True,
                        "ana_subfolder_name": "analysis_results", "ana_save_qc": False,
                        "ana_iou_report": [
                            {"channels": [1, 2], "threshold": .35, "intensity_channels": [2, 3],
                             "metrics": ["mean", "min_max", "area"]},
                            {"channels": [2, 3], "threshold": .35, "intensity_channels": ["own"],
                             "metrics": ["mean"]}]}
            cfg.write_text(json.dumps(settings))
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"
            result = subprocess.run([sys.executable, str(script), "--config", str(cfg)],
                                    check=True, text=True, capture_output=True)
            status = json.loads((out / "analysis_run_summary.json").read_text())
            self.assertEqual(status["analyzed"], 1, result.stdout)
            row = pd.read_excel(out / "combined_analysis_summary.xlsx").iloc[0]
            self.assertEqual((row.iou_ch1_ch2_matched_pair_count, row.iou_ch2_ch3_matched_pair_count), (2, 1))
            self.assertEqual(row.channel_1_roi_intensity_ch1_count, 2)
            self.assertEqual(row.drawn_roi_alignment, "saved polygon")
            pairs = pd.read_csv(out / row.iou_ch1_ch2_matched_objects_file).set_index("ch1_label")
            self.assertEqual(pairs.loc[12, "ch1_matched_area_px"], 3)
            self.assertEqual(pairs.loc[12, "ch1_matched_max_intensity_ch3"], raw[4, 3] * 4)
            self.assertIn("ch2_matched_min_intensity_ch2", pairs)
            self.assertTrue((out / row.iou_ch2_ch3_matched_objects_file).is_file())
            html = (out / "analysis_report.html").read_text(encoding="utf-8")
            self.assertLess(html.index("Project-wide measurements"), html.index("First analyzed image"))
            self.assertIn("Channel 1 ROI", html)
            self.assertIn("IoU 2 &amp; 3", html)
            self.assertIn("Source channels 0, 1, 2, 3", html)
            self.assertNotIn("Channel 0 ROI", html)
            self.assertNotIn("href=", html)
            with Image.open(out / "analysis_first_image.png") as image:
                self.assertEqual(image.mode, "RGB")

            (masks / "Slide_slice01_roi01_test_mask_overview.tif").unlink()
            result = subprocess.run([sys.executable, str(script), "--config", str(cfg)],
                                    check=True, text=True, capture_output=True)
            status = json.loads((out / "analysis_run_summary.json").read_text())
            self.assertEqual(status["analyzed"], 0, result.stdout)
            self.assertIn("Drawn slide ROI missing", status["error_samples"][0]["message"])

            settings["ana_region_mode"] = "whole"
            cfg.write_text(json.dumps(settings))
            subprocess.run([sys.executable, str(script), "--config", str(cfg)],
                           check=True, text=True, capture_output=True)
            row = pd.read_excel(out / "combined_analysis_summary.xlsx").iloc[0]
            self.assertEqual(row.analysis_region, "whole image")
            self.assertEqual(row.channel_1_roi_intensity_ch1_count, 3)
            self.assertEqual(row.iou_ch1_ch2_matched_pair_count, 3)
            self.assertTrue(pd.isna(row.roi_area_pixels))

    def test_region_modes_apply_to_primary_and_imported_images_and_iou(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            run = project / "Segmentation"
            tissue = project / "tissue"
            tissue.mkdir()
            labels = np.zeros((10, 10), np.uint16)
            labels[1:4, 1:5], labels[7:9, 8:10] = 1, 2
            raw = np.arange(100, dtype=np.uint16).reshape(labels.shape)
            roi = np.uint8(raw % 10 < 3)
            for name in ("paired", "missing", "empty"):
                sample = run / name
                sample.mkdir(parents=True)
                for ch in (0, 1):
                    tifffile.imwrite(sample / f"{name}_split_ch{ch}.tif", raw)
                    tifffile.imwrite(sample / f"{name}_predict_original_ch{ch}.tif", labels)
            tifffile.imwrite(tissue / "paired.tif", roi)
            tifffile.imwrite(tissue / "empty.tif", roi * 0)
            external = import_external_images(project, [(
                run / "paired" / "paired_split_ch0.tif",
                run / "paired" / "paired_predict_original_ch0.tif", tissue / "paired.tif"
            )], binary=False, mask_channel=0)
            cfg = project / "settings.json"
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"
            for mode, expected in (("auto", 2), ("roi", 1), ("whole", 2)):
                out = project / mode
                cfg.write_text(json.dumps({
                    "project_output_folder": str(project), "ana_microsam_output_root": str(run),
                    "output_root_folder": str(out), "ana_imports": [external],
                    "ana_region_mode": mode, "ana_measurement_output": True, "ana_save_qc": False,
                    "ana_roi_mask_folder": str(tissue), "ana_subfolder_name": mode,
                    "ana_iou_report": {"channels": [0, 1], "threshold": .35, "intensity": 0},
                }))
                result = subprocess.run([sys.executable, str(script), "--config", str(cfg)],
                                        check=True, text=True, capture_output=True)
                status = json.loads((out / "analysis_run_summary.json").read_text())
                self.assertEqual(status["region_mode"], mode)
                self.assertEqual(status["analyzed"], 2 if mode == "roi" else 4, result.stdout)
                table = pd.read_excel(out / "combined_analysis_summary.xlsx").set_index("project_name")
                for name in ("paired", "paired_split_ch0"):
                    row = table.loc[name]
                    self.assertEqual(row.channel_0_roi_intensity_ch0_count, expected)
                    if mode == "roi":
                        self.assertEqual(row.channel_0_roi_intensity_ch0_average_area_px, 6)
                        self.assertEqual(row.analysis_region, "tissue ROI")
                    elif mode == "whole":
                        self.assertTrue(pd.isna(row.roi_area_pixels))
                self.assertEqual(table.loc["paired"].iou_matched_pair_count, expected)
                if mode == "roi":
                    self.assertEqual({x["sample"] for x in status["error_samples"]}, {"empty", "missing"})
                    self.assertTrue(pd.isna(table.loc["missing"].channel_0_roi_intensity_ch0_count))
                    self.assertIn("Use ROI", (out / "analysis_report.html").read_text(encoding="utf-8"))

    def test_preview_keeps_source_signal_inside_thick_roi_and_iou_outlines(self):
        first = np.zeros((48, 48), np.uint16)
        second = np.zeros_like(first)
        first[10:36, 10:36] = 1
        second[18:34, 16:44] = 2
        predictions = {1: first, 2: second}
        empty = np.zeros_like(first)
        source_only = empty.copy()
        source_only[0:8] = 200
        background = np.arange(48 * 48, dtype=np.uint16).reshape(first.shape)
        raw = {0: source_only, 1: background, 2: empty}
        pair = pd.DataFrame({"ch1_label": [1], "ch2_label": [2]})
        plain, _, _ = composite_preview({1: empty, 2: empty}, raw.keys(), raw.get, [])
        overlay, _, sources = composite_preview(predictions, raw.keys(), raw.get, [((1, 2), pair)])
        self.assertEqual(sources, [0, 1, 2])
        self.assertGreater(overlay[3, 4, 2], overlay[3, 4, 0])
        np.testing.assert_array_equal(overlay[24, 24], plain[24, 24])
        np.testing.assert_array_equal(overlay[13, 13], plain[13, 13])
        np.testing.assert_array_equal(overlay[8:11, 25], [CHANNEL_COLORS[1]] * 3)
        self.assertTrue(np.any(np.all(overlay[16:19, 22:30] == IOU_COLORS[0], axis=-1)))


if __name__ == "__main__":
    unittest.main()
