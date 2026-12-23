"""Exercise the comparison field without opening windows or loading any models."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from cellmatchr.training_compare_dialog import _TrialDialog, _epoch_choices, _suggestion
from cellmatchr.training_models import training_input_choices


def _field(value):
    field = Mock()
    field.get.return_value = value
    return field


def _dialog(raw):
    weights = Mock()
    weights.current.return_value = 0
    return SimpleNamespace(
        backend="cellpose", weights=weights, options=[("cpsam", ("cpsam", "Downloaded"))],
        epoch_value=_field(raw), presets={"Default training": _field(True)},
        preset_checks={"Default training": Mock()}, add=Mock(), message=Mock(),
        modes={"raw_percentile": _field(True), "native": _field(True)},
        input_labels={"raw_percentile": "Scaled", "native": "Original"},
        queue=[], table=Mock(), _refresh=Mock(),
    )


class EpochComparisonTests(unittest.TestCase):
    def test_recommendation_applies_only_to_unmodified_default(self):
        dialog = _dialog("")
        dialog.preset_checks["High precision"] = Mock()
        for value in ("", "37", "15,40", "invalid", ""):
            dialog.epoch_value.get.return_value = value
            _TrialDialog._count(dialog)
            for name, check in dialog.preset_checks.items():
                text = check.configure.call_args.kwargs["text"]
                self.assertEqual("Recommended" in text, value == "" and name == "Default training")

    def test_order_whitespace_and_deduplication(self):
        self.assertEqual(_epoch_choices("  ", "cellpose"), [None])
        self.assertEqual(_epoch_choices("40, 30, 40 ,100", "cellpose"), [40, 30, 100])
        self.assertEqual(_epoch_choices("1, 500", "microsam"), [1, 500])
        self.assertEqual(_epoch_choices("1", "stardist"), [1])

    def test_invalid_limit_blocks_entire_addition(self):
        for raw in ("40,", "5, ,30", "0", "1, 30", "501", "-4", "5.1", "2 4", "a"):
            with self.subTest(raw=raw):
                dialog = _dialog(raw)
                _TrialDialog._count(dialog)
                dialog.add.configure.assert_called_with(state="disabled")
                _TrialDialog._add(dialog)
                self.assertEqual(dialog.queue, [])
                self.assertIn("2 to 500", dialog.message.configure.call_args.kwargs["text"])

    def test_each_input_gets_each_requested_limit_once(self):
        dialog = _dialog("30,40,100,40")
        _TrialDialog._count(dialog)
        self.assertIn("6 combinations", dialog.message.configure.call_args.kwargs["text"])
        _TrialDialog._add(dialog)
        self.assertEqual([(row["preprocess"], row["epochs"]) for row in dialog.queue],
                         [(mode, n) for mode in ("raw_percentile", "native") for n in (30, 40, 100)])
        # With overrides the two presets resolve to identical settings.
        dialog.presets["Short trial"] = _field(True)
        _TrialDialog._add(dialog)
        self.assertEqual(len(dialog.queue), 6)
        dialog.epoch_value.get.return_value = ""
        _TrialDialog._add(dialog)
        self.assertEqual([row["epochs"] for row in dialog.queue[6:]], [11, 11])

    def test_brightfield_examples_are_family_specific(self):
        for backend, limits in (("cellpose", "30, 40, 100"), ("microsam", "5, 20, 100"),
                                ("stardist", "2 and 5")):
            for brightfield in (True, False):
                mode = "brightfield_invert" if brightfield else "raw_percentile"
                choices = training_input_choices(mode, backend, brightfield)
                self.assertIn(limits, _suggestion(backend, brightfield, choices))
                if not brightfield:
                    self.assertIn("mild background subtraction", _suggestion(backend, brightfield, choices))

    def test_microsam2_compares_project_with_a_distinct_available_input(self):
        for mode, bright in (("brightfield_invert", True), ("native", False), ("tile_clahe_mild", False)):
            choices = training_input_choices(mode, "microsam2", bright)
            suggestion = _suggestion("microsam2", bright, choices)
            self.assertIn(choices[mode], suggestion)
            other = "tile_clahe_mild" if mode == "native" else "native"
            self.assertIn(choices[other], suggestion)
            self.assertIn("F1", suggestion)


if __name__ == "__main__":
    unittest.main()
