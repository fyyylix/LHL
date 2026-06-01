"""High-level candidate classifier API (flow-volume loop / table / neither).

Wraps the ResNet-18 model (:mod:`mp_cgh.classification.model_loader`) and the decision
rule (:mod:`mp_cgh.classification.prediction_utils`) into a few simple functions the
extraction pipeline and the PySide6 app call.

Each prediction classifies ONE cropped candidate region image (an ``all_images``
``table_*.png`` or ``candidate_*.png``) -- never a full page. The model does not detect
regions; region detection is done upstream by ``table_extractor`` / ``fvl_extractor``.

Typical use::

    from mp_cgh.classification.fvl_classifier import classify_case_candidates
    result = classify_case_candidates(case_dir)
    result["selected_table"]  # best "table" crop (or None)
    result["selected_fvl"]    # best "fv_loop" crop (or None)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from mp_cgh.classification.model_loader import (
    DEFAULT_MODEL_PATH,
    build_transform,
    load_classifier,
)
from mp_cgh.classification.prediction_utils import (
    ROLE_FVL,
    ROLE_TABLE,
    Prediction,
    decide,
)

try:
    import torch
except ImportError:  # pragma: no cover - ML extras may be absent
    torch = None


def _predict_tensor(model: Any, transform: Any, image_path: Path, device: str) -> Prediction:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    return decide(probs, image_path=str(image_path))


def predict_crop(
    image_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cpu",
) -> Prediction:
    """Classify a single candidate crop as fv_loop / not_fv_loop / table."""
    model = load_classifier(model_path, device)
    transform = build_transform()
    return _predict_tensor(model, transform, Path(image_path), device)


def predict_crops(
    image_paths: Iterable[str | Path],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cpu",
) -> list[Prediction]:
    """Classify many crops, building the model and transform once."""
    model = load_classifier(model_path, device)
    transform = build_transform()
    return [
        _predict_tensor(model, transform, Path(image_path), device)
        for image_path in image_paths
    ]


def classify_case_candidates(
    case_dir: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cpu",
) -> dict[str, Any]:
    """Classify every candidate crop in a case and pick the best table and FVL.

    Scores all ``all_images/table_*.png`` (grid-detected) and ``candidate_*.png``
    (region-detected) crops, then selects the highest-confidence crop for each target
    role. If no crop is classified into a role, that selection is ``None``. The final
    pick is still expected to be confirmed by the human-verification step in the UI.
    """
    case_dir = Path(case_dir)
    all_images_dir = case_dir / "all_images"
    crop_paths = sorted(all_images_dir.glob("table_*.png")) + sorted(
        all_images_dir.glob("candidate_*.png")
    )
    predictions = predict_crops(crop_paths, model_path=model_path, device=device)

    best_table = _best_for_role(predictions, ROLE_TABLE)
    best_fvl = _best_for_role(predictions, ROLE_FVL)
    return {
        "case_dir": str(case_dir),
        "model_path": str(model_path),
        "crop_count": len(crop_paths),
        "predictions": [_prediction_to_dict(prediction) for prediction in predictions],
        "selected_table": _prediction_to_dict(best_table) if best_table else None,
        "selected_fvl": _prediction_to_dict(best_fvl) if best_fvl else None,
    }


def _best_for_role(predictions: list[Prediction], role: str) -> Prediction | None:
    matches = [prediction for prediction in predictions if prediction.role == role]
    if not matches:
        return None
    return max(matches, key=lambda prediction: prediction.confidence)


def _prediction_to_dict(prediction: Prediction) -> dict[str, Any]:
    return {
        "image": prediction.image_path,
        "label": prediction.label,
        "role": prediction.role,
        "confidence": round(prediction.confidence, 4),
        "probabilities": {
            name: round(prob, 4) for name, prob in prediction.probabilities.items()
        },
    }
