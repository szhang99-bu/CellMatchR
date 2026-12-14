import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from cellmatchr.analysis_measurements import default_measurements, roi_sources, measure_regions, measurement


class MeasurementTests(unittest.TestCase):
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
