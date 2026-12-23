"""Comparison files must preserve recorded outcomes and remain usable offline."""

import csv
import tempfile
import unittest
from pathlib import Path

from cellmatchr.training_ranking import write_ranking
from cellmatchr.training_report import compare_scores


class TrainingRankingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "Training_Reports" / "Comparison"
        self.run = dict(number=1, name="Model A", backend="microsam", base="vit_b_lm",
                        preset="Standard", preprocess="brightfield_invert", epochs=5,
                        advanced={"freeze_encoder": True}, status="Saved", rank=1)
        self.run["comparison"] = compare_scores([{
            "before": dict(true_positive=0, false_positive=0, missed_cell=2),
            "after": dict(true_positive=2, false_positive=1, missed_cell=0),
        }])

    def render(self, rows, keep_all=False, mode="automatic"):
        write_ranking(self.folder, rows, keep_all=keep_all, validation_mode=mode)
        page = (self.folder / "comparison.html").read_text(encoding="utf-8")
        with (self.folder / "comparison.csv").open(encoding="utf-8-sig", newline="") as file:
            return page, list(csv.DictReader(file))

    def report(self, folder):
        folder.mkdir(parents=True)
        (folder / "report.html").touch()
        return str(folder / "report.json")

    def test_ranked_first_preserves_outcomes_metrics_and_queue_order(self):
        rows = [dict(self.run, number=2, name="Model B", status="Failed", comparison=None,
                     rank=None, error="No <cells> & failed"),
                dict(self.run, number=3, name="Model C", status="Report only", rank=2),
                self.run, dict(self.run, number=4, name="Model D", status="Unscored",
                               comparison=None, rank=None)]
        page, records = self.render(rows)
        self.assertEqual([r["Model"] for r in records], ["Model A", "Model C", "Model B", "Model D"])
        self.assertEqual([r["number"] for r in rows], [2, 3, 1, 4])
        self.assertLess(page.index("Model C"), page.index("Model B"))
        self.assertEqual(records[0]["Precision before"], "")
        self.assertEqual(records[0]["F1 score after"], "0.8")
        self.assertEqual(records[0]["Missed cells change"], "-2")
        self.assertEqual(records[2]["F1 score after"], "")
        self.assertEqual(records[2]["Error"], "No <cells> & failed")
        for phrase in ("+80.00 pp", "66.67%", "100.00%", "No &lt;cells&gt; &amp; failed",
                       "Inverted brightfield", "Freeze encoder", "only the highest-ranked",
                       "previously unseen", "size, shape and intensity filters were off"):
            self.assertIn(phrase, page)

    def test_links_and_names_are_escaped_and_links_stay_in_reports(self):
        link = self.report(self.folder.parent / "Study #1 & 2")
        other = self.report(self.root / "Other folder")
        page, data = self.render([
            dict(self.run, name="=2+2 <script>", report_path=link),
            dict(self.run, name="Other", rank=2, number=2, report_path=other),
        ], keep_all=True, mode="patch")
        self.assertIn('href="../Study%20%231%20%26%202/report.html"', page)
        self.assertEqual(data[0]["Report"], "../Study%20%231%20%26%202/report.html")
        self.assertNotIn("Other%20folder", page)
        self.assertEqual(data[1]["Report"], "")
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertEqual(data[0]["Model"], "'=2+2 <script>")
        self.assertIn("keep all trained models", page)
        self.assertIn("other parts of that image", page)

    def test_epoch_metadata_keeps_legacy_requests_and_unknown_outcomes_separate(self):
        page, data = self.render([
            dict(self.run, requested_epochs=5, completed_epochs=4, selected_epoch=2),
            dict(self.run, number=2, rank=None, status="Failed", comparison=None),
        ])
        self.assertEqual([(r["Epochs"], r["Epochs completed"], r["Selected epoch"]) for r in data],
                         [("5", "4", "2"), ("5", "", "")])
        for text in ("Epochs requested</dt><dd>5", "Epochs completed</dt><dd>4",
                     "Selected epoch</dt><dd>2", "Selected epoch</dt><dd>—",
                     "CellMatchR measures F1 after training"):
            self.assertIn(text, page)

    def test_no_valid_scores_or_missing_reports(self):
        run = dict(self.run, comparison=None, rank=None, status="Failed",
                   report_path=str(self.folder.parent / "Missing" / "report.json"))
        page, data = self.render([run])
        self.assertIn("No runs could be ranked", page)
        self.assertNotIn("Open individual report", page)
        self.assertEqual(data[0]["Rank"], "")
        self.assertEqual(data[0]["F1 score change"], "")
        page, data = self.render([])
        self.assertEqual(data, [])
        self.assertIn("No runs could be ranked", page)

    def test_epoch_limits_scope_and_best_starting_model_warning(self):
        def run(rank, limit, tp, mode="brightfield_invert"):
            scores = compare_scores([{
                "before": dict(true_positive=900, false_positive=100, missed_cell=100),
                "after": dict(true_positive=tp, false_positive=1000-tp, missed_cell=1000-tp),
            }])
            return dict(self.run, rank=rank, number=rank, epochs=limit, preprocess=mode,
                        comparison=scores, roi_comparison=scores, whole_comparison=self.run["comparison"],
                        score_scope="roi", scoring_warnings=["Check <mask>"])
        page, rows = self.render([run(1, 100, 895), run(2, 40, 890), run(3, 30, 889),
                                  run(4, 5, 889, "raw_percentile")])
        self.assertIn("No retrained model beat", page)
        self.assertIn("Check &lt;mask&gt;", page)
        self.assertIn("F1 by region", page)
        self.assertIn("3, 2, 1</th><td>1</td><td>100</td><td>89.50%</td><td>40</td>", page)
        self.assertEqual(rows[0]["ROI F1 after"], "0.895")
        self.assertEqual(rows[0]["Whole field F1 after"], "0.8")
        self.assertEqual(rows[0]["Primary scoring region"], "roi")
