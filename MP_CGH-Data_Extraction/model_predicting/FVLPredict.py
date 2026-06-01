import glob
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2


parent_directory = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = parent_directory.parent / "graph_model"
MODEL_CACHE_DIR = parent_directory.parent / "data" / "results" / "model_cache"


class FVLPredictDataset(Dataset):
    """Load flow-volume-loop crops from a folder for graph model prediction."""

    def __init__(
        self,
        image_size=(256, 256),
        image_path=".",
        image_suffix="_flow_loop.png",
    ):
        self.images = []
        self.image_names = []
        transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

        for fvl_img_file in sorted(glob.glob(str(image_path) + "/*" + image_suffix)):
            image = Image.open(fvl_img_file).convert("RGB")
            image = image.resize(image_size)
            self.images.append(transform(image))
            self.image_names.append(Path(fvl_img_file).name.removesuffix(image_suffix))

    def normalize(self):
        return None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {"images": self.images[index], "names": self.image_names[index]}

    def __add__(self, other):
        self.images.extend(other.images)
        self.image_names.extend(other.image_names)
        return self


class MLC(nn.Module):
    def __init__(self, num_classes):
        super(MLC, self).__init__()
        self.resnet = models.resnet18(weights=None)
        self.in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(self.in_features, num_classes)

    def forward(self, x):
        x = self.resnet(x)
        return x


def predict_with_model(model, data_loader, device):
    model.eval()
    predictions_labels = []
    predictions_probs = []
    file_names = []

    with torch.no_grad():
        for D in data_loader:
            images = D["images"].to(device)
            names = D["names"]
            outputs = model(images)
            predicted_probs = torch.sigmoid(outputs)
            predicted_labels = (predicted_probs > 0.5).float()

            predictions_labels.extend(predicted_labels.cpu().numpy())
            predictions_probs.extend(predicted_probs.cpu().numpy())
            file_names.extend(names)

    return np.array(predictions_labels), np.array(predictions_probs), file_names


def _repack_extracted_checkpoint(model_dir: Path) -> Path:
    """Create a loadable PyTorch archive from an extracted checkpoint folder."""
    model_dir = Path(model_dir)
    source_files = [path for path in model_dir.rglob("*") if path.is_file()]
    if not source_files:
        raise FileNotFoundError(f"No checkpoint files found in: {model_dir}")

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = MODEL_CACHE_DIR / f"{model_dir.name}.pth"
    newest_source_mtime = max(path.stat().st_mtime for path in source_files)
    if cache_path.exists() and cache_path.stat().st_mtime >= newest_source_mtime:
        return cache_path

    with zipfile.ZipFile(cache_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in source_files:
            archive_name = f"{model_dir.name}/{path.relative_to(model_dir).as_posix()}"
            info = zipfile.ZipInfo(archive_name)
            info.date_time = (2026, 1, 1, 0, 0, 0)
            archive.writestr(info, path.read_bytes())

    return cache_path


def _resolve_model_path(model_path: str | Path) -> Path:
    model_path = Path(model_path)
    if model_path.is_dir():
        return _repack_extracted_checkpoint(model_path)
    return model_path


def predict_from_directory(dir_path, model_path=DEFAULT_MODEL_PATH):
    dataset = FVLPredictDataset(image_path=dir_path)
    if len(dataset) == 0:
        return np.empty((0, 2)), np.empty((0, 2)), []

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MLC(num_classes=2).to(device)

    resolved_model_path = _resolve_model_path(model_path)
    if not resolved_model_path.exists():
        raise FileNotFoundError(f"FVL graph model not found: {resolved_model_path}")

    params = torch.load(resolved_model_path, map_location=device)
    model.load_state_dict(params["state_dict"])
    return predict_with_model(model, dataloader, device)


def write_predictions_json(dir_path, output_path, model_path=DEFAULT_MODEL_PATH):
    labels, probabilities, names = predict_from_directory(dir_path, model_path=model_path)
    records = []
    for name, label_row, probability_row in zip(names, labels, probabilities):
        records.append(
            {
                "case_id": name,
                "labels": [float(value) for value in label_row],
                "probabilities": [float(value) for value in probability_row],
            }
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    predict_from_directory(parent_directory / "test_images")
