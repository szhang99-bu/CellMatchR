import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cellmatchr.decision_profiles import (DEFAULT_DECISIONS, active_decisions, load_profile,
                                          save_profile, validate_decisions)


class DecisionProfileTests(unittest.TestCase):
    def test_profile_round_trip_and_active_settings(self):
        with TemporaryDirectory() as tmp:
            profile = Path(tmp) / "Faint signals.cmrlabels"
            active = Path(tmp) / "validator_buttons.json"
            rows = [dict(item) for item in DEFAULT_DECISIONS]
            rows[2].update(word="Dim cell", key="d")
            rows.append({"word": "Other", "key": "1"})
            save_profile(profile, rows)
            self.assertFalse(active.exists())
            result = load_profile(profile)
            self.assertEqual(result, validate_decisions(rows))
            save_profile(active, result, portable=False)
            self.assertEqual(active_decisions(active), result)
            self.assertEqual([row["word"] for row in result if row.get("review_default")], ["Dim cell"])
            self.assertEqual(set(json.loads(profile.read_text())), {"categories", "review_default", "version", "format"})

    def test_reserved_shortcuts_duplicates_and_wrong_files(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.cmrlabels"
            save_profile(path, DEFAULT_DECISIONS)
            good = path.read_bytes()
            for word, key in (("Artifact", "r"), ("X", "Down"), ("X", "z"), ("X", "Z"),
                              ("X", "Shift_R"), ("X", "Button-1"), ("X", "F5"), ("x", "A"),
                              ("CELL", "b"), ("", "b"), ("cell\tgroup", "c")):
                with self.subTest(word=word, key=key), self.assertRaises(ValueError):
                    save_profile(path, [{"word": "Cell", "key": "a"}, {"word": word, "key": key}])
                self.assertEqual(path.read_bytes(), good)
            with self.assertRaises(ValueError):
                load_profile(path.with_suffix(".json"))
            for malformed in ("{", "{}", "[]", '{"categories": []}'):
                path.write_text(malformed)
                with self.assertRaises(ValueError):
                    load_profile(path)
            data = json.loads(good)
            data["categories"][0]["key"] = "Shift"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_profile(path)

    def test_legacy_local_settings_preserve_reserved_z_for_mouse_only(self):
        with TemporaryDirectory() as tmp:
            active = Path(tmp) / "validator_buttons.json"
            active.write_text(json.dumps({"categories": [{"word": "Bright", "key": "z"},
                                                          {"word": "Dim", "key": "Up"}]}))
            rows = active_decisions(active)
            self.assertEqual([item["word"] for item in rows], ["Bright", "Dim"])
            self.assertTrue(rows[1]["review_default"])
            with self.assertRaises(ValueError):
                save_profile(Path(tmp) / "legacy.cmrlabels", rows)
