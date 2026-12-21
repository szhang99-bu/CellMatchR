import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import tifffile

from cellmatchr.analysis_guide import guide_sections
from cellmatchr.analysis_measurements import (DEFAULT_LABELS, cell_counts, consolidate_groups, label_groups,
                                             label_title, load_measurements, measurement)
from cellmatchr.analysis_report import metric_label


class AnalysisLabelTests(unittest.TestCase):
    def test_cell_label_guide_explains_counts_and_object_columns(self):
        title, sections = guide_sections("labels")
        self.assertEqual(title, "Cell labels")
        text = " ".join(body for _, body in sections)
        for term in ("All", "ARTIFACT", "Unlabeled", "custom", "Cell counts", "cell_labels", "decision"):
            self.assertIn(term, text)

    def test_all_and_single_label_produce_the_same_full_source_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run, out = project / "Segmentation", project / "Analysis"
            for name in ("a", "b"):
                folder = run / name
                folder.mkdir(parents=True)
                mask = np.arange(12, dtype=np.uint16).reshape(3, 4)
                mask[mask > 6] = 0
                tifffile.imwrite(folder / f"{name}_predict_original_ch1.tif", mask)
            review = run / "b" / "ROI Validation Results"
            review.mkdir()
            (review / "roi_verification_results_ch1.tsv").write_text(
                "ROI_ID\tDecision\n1\tYES\n2\tNO\n3\tMAYBE\n4\tARTIFACT\n5\tDim\n6\t\n")
            cfg = project / "settings.json"
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"
            for selected in ((), ("YES",)):
                spec = measurement("channel", [1], None, ["area"], selected)
                cfg.write_text(json.dumps({
                    "ana_microsam_output_root": str(run), "output_root_folder": str(out),
                    "ana_measurements": [spec.config()], "ana_save_qc": False,
                    "ana_subfolder_name": "analysis_results",
                }))
                subprocess.run([sys.executable, str(script), "--config", str(cfg), "--measurement-output"],
                               capture_output=True, text=True, check=True)
                counts = pd.read_excel(out / "combined_analysis_summary.xlsx", sheet_name="Cell counts")
                counts = counts.set_index("Image")
                for name, expected in (("a", [6, 0, 0, 0, 0, 6, 0]), ("b", [5, 1, 1, 1, 1, 1, 1])):
                    output = run / name / "analysis_results"
                    summary = pd.read_csv(output / f"{name}_summary.csv").iloc[0]
                    suffixes = ("total_count", "validation_yes_count", "validation_no_count",
                                "validation_maybe_count", "custom_DIM_count", "unlabeled_count", "artifacts_removed")
                    self.assertEqual([summary["channel_1_" + key] for key in suffixes], expected)
                    headings = ["Total cells", "YES", "NO", "MAYBE", "Label · Dim", "Unlabeled", "ARTIFACT excluded"]
                    self.assertEqual(counts.loc[name, headings].tolist(), expected)
                objects = pd.read_csv(run / "b" / "analysis_results" / "b_measurements.csv")
                self.assertEqual(objects.decision.tolist(),
                                 ["YES"] if selected else ["YES", "NO", "MAYBE", "DIM", "Unlabeled"])
                self.assertEqual(objects.cell_labels.unique().tolist(), [label_title(selected)])

    def test_all_combinations_and_legacy_plan(self):
        groups = label_groups(("MAYBE", "NO", "YES", "YES", "ARTIFACT"))
        self.assertEqual([label_title(g) for g in groups],
                         ["All", "YES", "NO", "MAYBE", "YES + NO", "YES + MAYBE", "NO + MAYBE"])
        self.assertEqual(len(label_groups("ABCDEF")), 63)
        self.assertEqual(label_groups(["POSITIVE", "DIM"]), [(), ("DIM",), ("POSITIVE",)])
        self.assertEqual(label_groups(["ONLY"]), [()])
        legacy = dict(operation="channel", channels=[1], intensity_channel=4, metrics=["mean"])
        records = [legacy, *[dict(legacy, labels=list(group)) for group in groups],
                   dict(legacy, metrics=["area", "mean"], labels=["maybe", " yes "])]
        plan = load_measurements(records)
        self.assertEqual(len(plan), 7)
        full = measurement("channel", [1], 4, ["mean"], ["maybe", " yes ", "no"])
        self.assertEqual(consolidate_groups([full, *plan], DEFAULT_LABELS), plan)
        self.assertEqual(len(consolidate_groups([full, *plan], [*DEFAULT_LABELS, "Dim"])), 8)
        self.assertEqual(consolidate_groups([full], DEFAULT_LABELS), [full])
        self.assertEqual(label_groups(["Dim", " DIM ", "Bright"]), [(), ("BRIGHT",), ("DIM",)])
        self.assertEqual(plan[0].config(), legacy)
        self.assertEqual(plan[0].key, "channel_1_roi_intensity_ch4")
        self.assertEqual(plan[5].metrics, ("mean", "area"))
        self.assertEqual(plan[5].labels, ("YES", "MAYBE"))
        self.assertEqual(load_measurements([x.config() for x in plan]), plan)
        for invalid in ("YES", [" "], [None], ["yes", " artifact "]):
            with self.assertRaises(ValueError):
                load_measurements([dict(legacy, labels=invalid)])
        custom = measurement("channel", [1], 4, ["mean"], ["A+B", "N_A"])
        self.assertNotEqual(custom.key, measurement("channel", [1], 4, ["mean"], ["A", "B", "N_A"]).key)
        self.assertIn("“A+B” + N_A", metric_label(custom.key + "_count"))

    def test_additional_roi_statistics_use_the_selected_counting_rule(self):
        labels = np.array([[0, 9000, 9000, 9000], [1, 1, 0, 0]], dtype=np.uint16)
        tissue = np.array([[0, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
        for rule, expected in (("centroid", 0), ("any_pixel", 1)):
            total, inside = [dict((name, n) for _, name, n in row) for row in
                             cell_counts(labels, {9000: "NO", 1: "ARTIFACT"}, tissue, rule)]
            self.assertEqual(total["Total cells"], 1)
            self.assertEqual((inside["NO"], inside["ARTIFACT excluded"]), (expected, 1))

    def test_counts_and_intensities_across_reviews_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            run, out, rois = project / "Segmentation", project / "Analysis", project / "tissue"
            rois.mkdir()
            labels = np.zeros((12, 28), np.uint16)
            for i in range(1, 9):
                labels[2:6, 3*i:3*i+2] = i
            for name in ("reviewed", "unreviewed"):
                folder = run / name
                folder.mkdir(parents=True)
                for channel in (1, 2):
                    tifffile.imwrite(folder / f"{name}_predict_original_ch{channel}.tif", labels)
                tifffile.imwrite(folder / f"{name}_split_ch4.tif", labels * 10)
                tifffile.imwrite(rois / f"{name}.tif", np.uint8(np.indices(labels.shape)[1] < 21))
            review = run / "reviewed" / "ROI Validation Results"
            review.mkdir()
            # IDs 7 and 8 are outside the ROI. ID 6 is unreviewed. ID 5 is a custom label.
            (review / "roi_verification_results_ch1.tsv").write_text(
                "ROI_ID\tDecision\n1\tYES\n2\tNO\n3\tMAYBE\n4\tARTIFACT\n5\tNA\n7\tARTIFACT\n8\tYES\n")
            (review / "roi_verification_results_ch2.tsv").write_text(
                "ROI_ID\tDecision\n1\tNO\n2\tYES\n3\tMAYBE\n4\tYES\n")
            groups = [*label_groups(DEFAULT_LABELS)[1:], DEFAULT_LABELS, (), ("NA",)]
            specs = [measurement("channel", [1], 4, ["area", "mean"], g) for g in groups]
            specs += [measurement(op, [1, 2], 4, ["mean"], ["YES", "MAYBE"])
                      for op in ("intersection", "union")]
            cfg = project / "settings.json"
            cfg.write_text(json.dumps({
                "project_output_folder": str(project), "ana_microsam_output_root": str(run),
                "output_root_folder": str(out), "ana_roi_mask_folder": str(rois),
                "ana_region_mode": "roi", "ana_measurements": [s.config() for s in specs],
                "ana_subfolder_name": "analysis_results", "ana_save_qc": True,
                "ana_iou_report": {"channels": [1, 2], "threshold": .35, "intensity": 4},
            }))
            script = Path(__file__).resolve().parents[1] / "cellmatchr" / "analysis.py"
            result = subprocess.run([sys.executable, str(script), "--config", str(cfg),
                                     "--use-saved-reviews", "--measurement-output"],
                                    capture_output=True, text=True, check=True)
            report = json.loads((out / "analysis_run_summary.json").read_text())
            self.assertEqual(report["analyzed"], 2, result.stdout)
            book = pd.read_excel(out / "combined_analysis_summary.xlsx", sheet_name=None)
            self.assertEqual(len(book["Measurement plan"]), len(specs))
            summary = book["Summary"].set_index("project_name")
            row = summary.loc["reviewed"]
            self.assertEqual((row.channel_1_total_count, row.channel_1_artifacts_removed,
                              row.channel_1_validation_yes_count, row.channel_1_validation_no_count,
                              row.channel_1_validation_maybe_count, row.channel_1_unlabeled_count,
                              row.channel_1_custom_NA_count), (5, 1, 1, 1, 1, 1, 1))
            self.assertEqual(row.iou_matched_pair_count, 5)
            objects = pd.read_csv(out / row.individual_objects_file, keep_default_na=False)
            ids = [[1], [2], [3], [1, 2], [1, 3], [2, 3], [1, 2, 3], [1, 2, 3, 5, 6], [5]]
            for spec, expected in zip(specs, ids):
                self.assertEqual(row[spec.key + "_count"], len(expected))
                self.assertEqual(row[spec.key + "_average_mean_intensity"], np.mean(expected) * 10)
                subset = objects[objects.measurement == spec.key]
                self.assertEqual(subset.roi_id.tolist(), expected)
                self.assertEqual(subset.cell_labels.unique().tolist(), [label_title(spec.labels)])
            self.assertEqual(row[specs[-2].key + "_count"], 1)
            self.assertEqual(row[specs[-2].key + "_average_mean_intensity"], 30)
            self.assertEqual(row[specs[-1].key + "_count"], 4)
            self.assertEqual(objects.loc[objects.measurement == specs[-1].key, "decision"].tolist(),
                             ["Ch 1 #1 YES", "Ch 2 #2 YES", "Ch 1 #3 MAYBE | Ch 2 #3 MAYBE", "Ch 2 #4 YES"])
            self.assertEqual(objects.loc[objects.measurement == specs[-2].key, "decision"].tolist(),
                             ["Ch 1 #3 MAYBE | Ch 2 #3 MAYBE"])
            pairs = pd.read_csv(out / row.iou_matched_objects_file, keep_default_na=False).set_index("ch1_label")
            self.assertEqual((pairs.loc[1, "ch1_decision"], pairs.loc[1, "ch2_decision"]), ("YES", "NO"))
            self.assertEqual((pairs.loc[5, "ch1_decision"], pairs.loc[5, "ch2_decision"]), ("NA", "Unlabeled"))
            other = summary.loc["unreviewed"]
            self.assertEqual(other[specs[0].key + "_count"], 0)
            self.assertTrue(pd.isna(other[specs[0].key + "_average_mean_intensity"]))
            self.assertEqual(other.channel_1_custom_NA_count, 0)
            self.assertEqual(other.channel_1_unlabeled_count, 6)
            self.assertEqual(len(book["Cell counts"]), 4)
            totals = pd.read_excel(out / "project_analysis_summary.xlsx", sheet_name="Cell counts")
            counts = totals.set_index("Channel").loc[1]
            self.assertEqual([counts[k] for k in ("Total cells", "YES", "NO", "MAYBE", "Label · NA",
                                                   "Unlabeled", "ARTIFACT excluded")], [11, 1, 1, 1, 1, 7, 1])
            html = (out / "analysis_report.html").read_text(encoding="utf-8")
            for text in ("Cell counts by review label", "Cell counts for each image", "ARTIFACT excluded",
                         "YES + MAYBE", "tissue ROI"):
                self.assertIn(text, html)


if __name__ == "__main__":
    unittest.main()
