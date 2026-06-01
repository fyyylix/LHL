"""Label definitions and decision helpers for the candidate classifier.

The classifier is a 3-class model. The class order is fixed by the training data
(``ImageFolder`` alphabetical order) and MUST NOT be reordered:

    index 0 -> "fv_loop"      -> the flow-volume-loop graph we want   (role: "fvl")
    index 1 -> "not_fv_loop"  -> neither a target table nor the FVL   (role: "neither")
    index 2 -> "table"        -> the spirometry table we want         (role: "table")

This module is intentionally torch-free so labels and the decision rule can be imported
and unit-tested without the ML dependencies. The model itself lives in
:mod:`mp_cgh.classification.model_loader` and :mod:`mp_cgh.classification.fvl_classifier`.
"""

from __future__ import annotations

from dataclasses import dataclass

# Raw class names in model-output order (ImageFolder alphabetical). Do not reorder.
CLASS_NAMES: tuple[str, ...] = ("fv_loop", "not_fv_loop", "table")

# Stable semantic roles the rest of the app reasons about.
ROLE_FVL = "fvl"
ROLE_TABLE = "table"
ROLE_NEITHER = "neither"

CLASS_INDEX_TO_ROLE: dict[int, str] = {
    0: ROLE_FVL,
    1: ROLE_NEITHER,
    2: ROLE_TABLE,
}


@dataclass(frozen=True)
class Prediction:
    """One classifier result for a single candidate crop."""

    image_path: str
    pred_index: int
    label: str  # raw class name, e.g. "table"
    role: str  # semantic role: "fvl" | "table" | "neither"
    confidence: float  # softmax probability of the predicted class
    probabilities: dict[str, float]  # class name -> probability

    @property
    def is_table(self) -> bool:
        return self.role == ROLE_TABLE

    @property
    def is_fvl(self) -> bool:
        return self.role == ROLE_FVL


def decide(probabilities: list[float], image_path: str) -> Prediction:
    """Turn a softmax probability vector into a :class:`Prediction` via the argmax rule.

    The teammate's training used a plain ``softmax`` + ``argmax`` with no confidence
    threshold, so we mirror that here. Callers that want a "reject if unsure" policy can
    inspect :attr:`Prediction.confidence` themselves.
    """
    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} probabilities, got {len(probabilities)}"
        )
    pred_index = max(range(len(probabilities)), key=lambda i: probabilities[i])
    return Prediction(
        image_path=str(image_path),
        pred_index=pred_index,
        label=CLASS_NAMES[pred_index],
        role=CLASS_INDEX_TO_ROLE[pred_index],
        confidence=float(probabilities[pred_index]),
        probabilities={
            name: float(prob) for name, prob in zip(CLASS_NAMES, probabilities)
        },
    )
