"""Evaluation helpers for language identification experiments."""

from collections import Counter
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# These are deliberately simple script and alphabet cues, not learned rules.
_URDU_LETTERS = frozenset("پچژگٹڈڑںھے")
_RUSSIAN_LETTERS = frozenset("ёыэЁЫЭ")
_LATIN_CUES = {
    "tr": frozenset("ıİşŞğĞ"),
    "vi": frozenset("đĐăĂơƠưƯ"),
    "pl": frozenset("ąćęłńśźżĄĆĘŁŃŚŹŻ"),
    "es": frozenset("ñÑ¿¡"),
    "de": frozenset("ßẞäöüÄÖÜ"),
    "pt": frozenset("ãõÃÕ"),
    "fr": frozenset("œŒæÆ"),
}


def majority_label(labels):
    """Return the most common label, with a stable lexical tie break."""
    counts = Counter(labels)
    if not counts:
        raise ValueError("Cannot choose a majority label from an empty sequence")
    best_count = max(counts.values())
    return min(label for label, count in counts.items() if count == best_count)


def _script_name(character):
    name = unicodedata.name(character, "")
    if "LATIN" in name:
        return "latin"
    if "CYRILLIC" in name:
        return "cyrillic"
    if "ARABIC" in name:
        return "arabic"
    if "HIRAGANA" in name or "KATAKANA" in name:
        return "kana"
    if "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name:
        return "han"
    if "DEVANAGARI" in name:
        return "devanagari"
    if "THAI" in name:
        return "thai"
    return None


def alphabet_prediction(text, fallback_label):
    """Predict a language from its dominant script and distinctive letters.

    ASCII-only Latin text has no reliable alphabet-only distinction among
    several supported languages; those cases use the training majority label.
    The function returns (prediction, whether a script/alphabet cue resolved it).
    """
    script_counts = Counter(
        script
        for character in text
        if character.isalpha()
        if (script := _script_name(character)) is not None
    )
    if not script_counts:
        return fallback_label, False

    top_count = max(script_counts.values())
    # Stable tie order for genuinely mixed-script short texts.
    script = min(name for name, count in script_counts.items() if count == top_count)

    if script == "latin":
        cue_counts = {
            language: sum(character in cues for character in text)
            for language, cues in _LATIN_CUES.items()
        }
        best = max(cue_counts.values(), default=0)
        if best:
            candidates = sorted(language for language, count in cue_counts.items() if count == best)
            return candidates[0], True
        return fallback_label, False

    if script == "cyrillic":
        return ("ru" if any(ch in _RUSSIAN_LETTERS for ch in text) else "bg"), True
    if script == "arabic":
        return ("ur" if any(ch in _URDU_LETTERS for ch in text) else "ar"), True
    if script == "kana":
        return "ja", True
    if script == "han":
        return "zh", True
    if script == "devanagari":
        return "hi", True
    if script == "thai":
        return "th", True
    return fallback_label, False


def alphabet_predictions(texts, fallback_label):
    predictions = []
    resolved = []
    for text in texts:
        prediction, was_resolved = alphabet_prediction(text, fallback_label)
        predictions.append(prediction)
        resolved.append(was_resolved)
    return predictions, resolved


def summarize_predictions(y_true, y_pred, labels):
    """Return aggregate metrics, per-class metrics and a labeled confusion matrix."""
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class = [
        {
            "label": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": int(report[label]["support"]),
        }
        for label in labels
    ]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    confusion = pd.DataFrame(cm, index=labels, columns=labels)
    confusion.index.name = "true_label"
    confusion.columns.name = "predicted_label"
    summary = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }
    return summary, per_class, confusion
