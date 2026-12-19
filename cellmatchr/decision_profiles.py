"""Portable review labels and shortcuts, independent of the viewer and image data."""

import json
from pathlib import Path

if __package__:
    from .file_paths import filesystem_path, write_json_atomically
else:
    from file_paths import filesystem_path, write_json_atomically


VAL_BUTTONS_FILE = str(Path.home() / ".cellmatchr" / "validator_buttons.json")
PROFILE_SUFFIX = ".cmrlabels"
DEFAULT_DECISIONS = (
    {"word": "YES", "key": "Left"},
    {"word": "NO", "key": "Right"},
    {"word": "MAYBE", "key": "Up", "review_default": True},
)
ARTIFACT_WORD = "ARTIFACT"
ROI_HIDE_KEYS = ("z", "Z")
RESERVED_KEYS = {"Shift", "Shift_L", "Shift_R", "Down", *ROI_HIDE_KEYS}
MAX_DECISIONS = 6
DECISION_COLORS = ("#40a02b", "#d20f39", "#fe640b", "#1e88e5", "#8e44ad", "#b8860b")


def validate_decisions(rows, *, legacy=False):
    """Validate the complete profile before replacing any settings or key bindings."""
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= MAX_DECISIONS:
        raise ValueError(f"Choose between 1 and {MAX_DECISIONS} decision buttons.")
    result, words, shortcuts = [], set(), set()
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or not isinstance(row.get("word"), str)
                or not isinstance(row.get("key"), str)):
            raise ValueError("Each decision needs a label and shortcut.")
        word, key = row["word"].strip(), row["key"].strip()
        if not word or not word.isprintable() or not key:
            raise ValueError("Each decision needs a single-line label and shortcut.")
        if word.upper() == ARTIFACT_WORD:
            raise ValueError("ARTIFACT is a fixed decision.")
        if key in RESERVED_KEYS and not (legacy and key in ROI_HIDE_KEYS):
            raise ValueError("Shift, Down and Z are reserved. Choose a different key.")
        if key not in ("Left", "Right", "Up"):
            if not (len(key) == 1 and key.isascii() and key.isalnum()):
                raise ValueError("Choose a letter, number or the Left, Right or Up arrow.")
            key = key.lower()
        if word.upper() in words or key in shortcuts:
            raise ValueError("Each label and shortcut must be unique.")
        words.add(word.upper())
        shortcuts.add(key)
        result.append({"word": word, "key": key, "color": DECISION_COLORS[i]})
        if row.get("review_default"):
            result[-1]["review_default"] = True
    return result


def save_profile(path, rows, *, portable=True):
    if portable and Path(path).suffix.lower() != PROFILE_SUFFIX:
        raise ValueError(f"Save the profile as a {PROFILE_SUFFIX} file.")
    rows = validate_decisions(rows)
    data = {"categories": [{"word": row["word"], "key": row["key"]} for row in rows],
            "review_default": next((row["word"] for row in rows if row.get("review_default")), "")}
    if portable:
        data.update(format="CellMatchR decision profile", version=1)
    write_json_atomically(path, data)


def load_profile(path, *, portable=True):
    if portable and Path(path).suffix.lower() != PROFILE_SUFFIX:
        raise ValueError(f"Choose a {PROFILE_SUFFIX} profile.")
    with open(filesystem_path(path), encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or (portable and (
            data.get("format") != "CellMatchR decision profile" or data.get("version") != 1)):
        raise ValueError("This file is not a supported CellMatchR decision profile.")
    rows = validate_decisions(data.get("categories"), legacy=not portable)
    if "review_default" in data:
        word = data["review_default"]
        preferred = next((row for row in rows if row["word"] == word), None)
        if word != "" and preferred is None:
            raise ValueError("The default review label is missing from this profile.")
    else:
        preferred = next((row for row in rows if row["word"].upper() == "MAYBE"), None)
        if preferred is None:
            preferred = next((row for row in rows if row["key"] == "Up"), rows[2] if len(rows) >= 3 else None)
    for row in rows:
        row.pop("review_default", None)
    if preferred is not None:
        preferred["review_default"] = True
    return rows


def active_decisions(path=VAL_BUTTONS_FILE):
    try:
        return load_profile(path, portable=False)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        print(f"[validator] Could not read decision buttons: {exc}")
    return validate_decisions(DEFAULT_DECISIONS)
