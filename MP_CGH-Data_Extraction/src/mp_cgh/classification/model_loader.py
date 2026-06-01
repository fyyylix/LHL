"""Load the flow-volume-loop / table candidate classifier (torchvision ResNet-18).

The checkpoint (``fvl_models/final_model.pth``) is a ``state_dict`` for a ResNet-18
whose final ``fc`` is replaced by ``Sequential(Dropout(0.3), Linear(512, 3))`` (3
classes). Inference preprocessing must match the training/validation transform exactly:
pad the shorter side with white to make a square, resize to 256x256, to-tensor, then
ImageNet normalization.

Torch is an optional (``requirements-ml.txt``) dependency, so it is imported lazily and
guarded: importing this module never fails just because torch is absent; the functions
that actually need it raise a clear error instead.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import torch
    from torch import nn
    from torchvision import models, transforms
except ImportError:  # pragma: no cover - ML extras may be absent
    torch = None
    nn = None
    models = None
    transforms = None

NUM_CLASSES = 3
_DROPOUT_P = 0.3
_INPUT_SIZE = (256, 256)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Default checkpoint location: the reserved, gitignored classification model dir.
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "fvl_models" / "final_model.pth"


class PadToSquare:
    """Pad the shorter side with white so the image is square before resizing.

    Mirrors the teammate's training transform: it preserves the candidate crop's aspect
    ratio (a wide table or a tall loop is not stretched) by centering it on a white
    square canvas.
    """

    def __init__(self, fill: int = 255) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width == height:
            return image
        side = max(width, height)
        fill = (255, 255, 255) if image.mode == "RGB" else self.fill
        padded = Image.new(image.mode, (side, side), fill)
        padded.paste(image, ((side - width) // 2, (side - height) // 2))
        return padded


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for the candidate classifier. Install the ML extras:\n"
            "    pip install -r requirements-ml.txt"
        )


def build_model() -> Any:
    """Build the ResNet-18 with the 3-class head (weights uninitialized)."""
    _require_torch()
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=_DROPOUT_P),
        nn.Linear(model.fc.in_features, NUM_CLASSES),
    )
    return model


def build_transform() -> Any:
    """Return the inference preprocessing pipeline (must match training)."""
    _require_torch()
    return transforms.Compose(
        [
            PadToSquare(fill=255),
            transforms.Resize(_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )


@lru_cache(maxsize=2)
def load_classifier(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    device: str = "cpu",
) -> Any:
    """Load model weights and return the model in eval mode (cached per path/device)."""
    _require_torch()
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {resolved}\n"
            "Place final_model.pth in src/mp_cgh/classification/fvl_models/."
        )
    model = build_model()
    state = torch.load(resolved, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
