import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from cellmatchr.analysis_guide import MEASUREMENTS, TOPICS, guide_sections
from cellmatchr.analysis_measurements import METRICS, default_measurements, roi_sources, measure_regions, measurement


class MeasurementTests(unittest.TestCase):
    def test_guide_covers_every_picker_and_export_column(self):
        self.assertEqual(set(MEASUREMENTS), set(METRICS))
        self.assertTrue(TOPICS.keys().isdisjoint(METRICS))
        for key, (label, columns, _) in METRICS.items():
            with self.subTest(metric=key):
                title, sections = guide_sections(key)
                self.assertEqual(title, label)
                details = dict(sections)
                for heading in ("Units", "Calculation and interpretation", "Example"):
                    self.assertTrue(details[heading].strip())
                self.assertEqual(details["Object CSV columns"].splitlines(), list(columns))

    def test_measurement_guide_examples(self):
        def example(values, metrics):
            raw = np.asarray(values, dtype=np.uint16)
            spec = measurement("channel", (1,), 4, metrics)
            return measure_regions(np.ones_like(raw), raw, None, "centroid", spec).iloc[0]

        row = example([[2, 2], [4, 12]], ["area", "mean", "min_max", "median", "mode", "density"])
        self.assertEqual((row.area_px, row.mean_intensity, row.min_intensity, row.max_intensity,
                          row.median_intensity, row.mode_intensity, row.integrated_intensity),
                         (4, 5, 2, 12, 3, 2, 20))
        self.assertEqual(example([[2, 4, 6]], ["std"]).intensity_std, 2)
        self.assertEqual(example([[2, 2, 4, 4]], ["mode"]).mode_intensity, 2)
        self.assertEqual(example(np.ones((3, 3)), ["perimeter"]).perimeter_px, 8)
        centers = example([[1, 3]], ["centroid", "center_of_mass"])
        self.assertEqual((centers.centroid_x, centers.center_of_mass_x), (0.5, 0.75))
        zero = example([[0]], ["std", "center_of_mass", "skewness", "kurtosis"])
        self.assertEqual(zero.intensity_std, 0)
        self.assertTrue(zero[["center_of_mass_y", "center_of_mass_x", "intensity_skewness",
                              "intensity_excess_kurtosis"]].isna().all())

    def test_crop_positions_keep_zero_and_missing_values(self):
        labels = np.array([[1, 1, 0], [0, 0, 2]], dtype=np.uint16)
        raw = np.array([[1, 3, 0], [0, 0, 0]], dtype=np.uint16)
        spec = measurement("channel", (1,), 4, ["centroid", "center_of_mass", "bounds"])
        local = measure_regions(labels, raw, None, "centroid", spec)
        slide = measure_regions(labels, raw, None, "centroid", spec, slide_origin=(12, 0))
        pd.testing.assert_frame_equal(slide[local.columns], local)
        self.assertFalse(any(key.startswith("slide_") for key in local))
        self.assertEqual(set(slide) - set(local), {f"slide_{key}" for key in
                         ("centroid_x", "centroid_y", "center_of_mass_x", "center_of_mass_y", "left_x", "top_y")})
        self.assertEqual(slide.slide_center_of_mass_x.iloc[0], 12.75)
        self.assertEqual(slide.slide_center_of_mass_y.iloc[0], 0)
        self.assertTrue(pd.isna(slide.slide_center_of_mass_x.iloc[1]))
        self.assertEqual(slide.slide_centroid_x.iloc[1], 14)

    def test_channel_options_are_ordered_and_defaults_follow_predictions(self):
        self.assertEqual(list(roi_sources([3, 1, 2])), [
            ("channel", (1,)), ("channel", (2,)), ("channel", (3,)),
            ("intersection", (1, 2)), ("union", (1, 2)),
            ("intersection", (1, 3)), ("union", (1, 3)),
            ("intersection", (2, 3)), ("union", (2, 3)),
            ("intersection", (1, 2, 3)), ("union", (1, 2, 3)),
        ])
        spec, = default_measurements([2])
        self.assertEqual(spec.intensity_channel, 2)
        self.assertEqual(spec.metrics, ("area", "mean", "min_max"))

    def test_region_geometry_and_intensity_use_the_same_roi(self):
        labels = np.array([[9000, 9000], [9000, 0]], dtype=np.uint32)
        raw = np.array([[2, 4], [6, 100]], dtype=np.uint16)
        spec = measurement("channel", (1,), 4,
                           ["area", "mean", "min_max", "density", "center_of_mass", "bounds"])
        row = measure_regions(labels, raw, None, "centroid", spec).iloc[0]
        self.assertEqual(row.roi_id, 9000)
        self.assertEqual(row.intensity_channel, 4)
        self.assertEqual((row.area_px, row.min_intensity, row.mean_intensity, row.max_intensity, row.integrated_intensity),
                         (3, 2, 4, 6, 12))
        self.assertEqual((row.height_px, row.width_px), (2, 2))
        self.assertAlmostEqual(row.center_of_mass_y, .5)

    def test_subprocess_exports_cross_channel_regions_and_uses_reviewed_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "Segmentation"
            sample = run / "sample"
            sample.mkdir(parents=True)
            ch1 = np.zeros((8, 9), np.uint16)
            ch2 = np.zeros_like(ch1)
            ch1[1:4, 1:4] = 20
            ch1[5:7, 1:3] = 27
            ch2[2:5, 2:5] = 10
            ch2[5:7, 6:9] = 12
            raw = np.arange(ch1.size, dtype=np.uint16).reshape(ch1.shape) + 100
            tifffile.imwrite(sample / "sample_predict_original_ch1.tif", ch1)
            tifffile.imwrite(sample / "sample_predict_original_ch2.tif", ch2)
            tifffile.imwrite(sample / "sample_split_ch4.tif", raw)
            review = sample / "ROI Validation Results"
            review.mkdir()
            (review / "roi_verification_results_ch1.tsv").write_text(
                "ROI_ID\tDecision\tNote\n27\tARTIFACT\t\n", encoding="utf-8")
            specs = [
                measurement("channel", (1,), 4, ["area", "mean"]),
                measurement("intersection", (1, 2), 4, ["area", "min_max"]),
                measurement("union", (1, 2), None, ["area"]),
            ]
            out = root / "Analysis"
            config = root / "settings.json"
            config.write_text(json.dumps({
                "ana_microsam_output_root": str(run), "output_root_folder": str(out),
                "ana_measurements": [item.config() for item in specs], "ana_save_qc": False,
                "ana_subfolder_name": "analysis_results",
            }), encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"
            result = subprocess.run([sys.executable, str(script), "--config", str(config),
                                     "--use-saved-reviews", "--measurement-output"],
                                    capture_output=True, text=True, check=True)
            report = json.loads((out / "analysis_run_summary.json").read_text())
            self.assertEqual(report["analyzed"], 1, result.stdout)
            table = pd.read_csv(sample / "analysis_results" / "sample_measurements.csv")
            self.assertEqual(table.loc[table.measurement == specs[0].key, "roi_id"].tolist(), [20])
            self.assertEqual(table.loc[table.measurement == specs[0].key, "mean_intensity"].iloc[0],
                             raw[1:4, 1:4].mean())
            self.assertEqual(table.loc[table.measurement == specs[1].key, "area_px"].tolist(), [4])
            self.assertEqual(table.loc[table.measurement == specs[2].key, "area_px"].tolist(), [14, 6])
            book = pd.read_excel(out / "combined_analysis_summary.xlsx", sheet_name=None)
            self.assertEqual(len(book["Measurement plan"]), 3)
            self.assertEqual(book["Summary"].loc[0, f"{specs[2].key}_count"], 2)


if __name__ == "__main__":
    unittest.main()
