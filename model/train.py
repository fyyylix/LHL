import argparse
import copy
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_INFERENCE_MODEL = None
_INFERENCE_DEVICE = None
_INFERENCE_CLASS_NAMES = None
_INFERENCE_IMAGE_SIZE = 224
REQUIRED_CLASSES = {"fv_loop", "not_fv_loop", "table"}
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "dataset"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"


@dataclass
class Config:
	data_dir: str = str(DEFAULT_DATA_DIR)
	output_dir: str = str(DEFAULT_OUTPUT_DIR)
	architecture: str = "resnet18"
	image_size: int = 256
	batch_size: int = 16
	num_epochs: int = 40
	learning_rate: float = 3e-4
	fine_tune_lr: float = 3e-5
	weight_decay: float = 1e-4
	label_smoothing: float = 0.05
	dropout: float = 0.3
	patience: int = 8
	train_split: float = 0.8
	seed: int = 42
	num_workers: int = 0
	use_balanced_sampler: bool = True


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


class PadToSquare:
	def __init__(self, fill: int = 255) -> None:
		self.fill = fill

	def __call__(self, image: Image.Image) -> Image.Image:
		width, height = image.size
		if width == height:
			return image

		side = max(width, height)
		if image.mode == "RGB":
			fill = (self.fill, self.fill, self.fill)
		else:
			fill = self.fill

		padded = Image.new(image.mode, (side, side), fill)
		padded.paste(image, ((side - width) // 2, (side - height) // 2))
		return padded


def get_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
	train_transform = transforms.Compose(
		[
			PadToSquare(fill=255),
			transforms.Resize((image_size, image_size)),
			transforms.RandomAffine(
				degrees=4,
				translate=(0.02, 0.02),
				scale=(0.95, 1.05),
				shear=2,
				fill=255,
			),
			transforms.RandomPerspective(distortion_scale=0.03, p=0.15, fill=255),
			transforms.ColorJitter(brightness=0.10, contrast=0.15),
			transforms.RandomAutocontrast(p=0.10),
			transforms.ToTensor(),
			transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
		]
	)

	val_transform = transforms.Compose(
		[
			PadToSquare(fill=255),
			transforms.Resize((image_size, image_size)),
			transforms.ToTensor(),
			transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
		]
	)
	return train_transform, val_transform


def _stratified_split_indices(targets: List[int], train_split: float, seed: int) -> Tuple[List[int], List[int]]:
	rng = np.random.default_rng(seed)
	by_class: Dict[int, List[int]] = {}
	for index, label in enumerate(targets):
		by_class.setdefault(int(label), []).append(index)

	train_indices: List[int] = []
	val_indices: List[int] = []
	for label, indices in by_class.items():
		shuffled = np.array(indices)
		rng.shuffle(shuffled)
		split = max(1, int(len(shuffled) * train_split)) if len(shuffled) > 1 else len(shuffled)
		train_indices.extend(shuffled[:split].tolist())
		val_indices.extend(shuffled[split:].tolist())

	rng.shuffle(train_indices)
	rng.shuffle(val_indices)
	return train_indices, val_indices


def _targets_for_indices(targets: List[int], indices: List[int]) -> List[int]:
	return [int(targets[index]) for index in indices]


def _build_balanced_sampler(targets: List[int], num_classes: int, seed: int) -> WeightedRandomSampler:
	counts = torch.bincount(torch.tensor(targets, dtype=torch.long), minlength=num_classes).float()
	if torch.any(counts == 0):
		raise ValueError(f"At least one class has zero samples in training split: {counts.tolist()}")

	sample_weights = torch.tensor([1.0 / counts[label].item() for label in targets], dtype=torch.float32)
	generator = torch.Generator()
	generator.manual_seed(seed)
	return WeightedRandomSampler(
		weights=sample_weights,
		num_samples=len(sample_weights),
		replacement=True,
		generator=generator,
	)


def make_data_loaders(config: Config) -> Tuple[DataLoader, DataLoader, List[str], Dict[str, int], List[int], List[int], int]:
	train_transform, val_transform = get_transforms(config.image_size)

	base_train_dataset = datasets.ImageFolder(config.data_dir, transform=train_transform)
	base_val_dataset = datasets.ImageFolder(config.data_dir, transform=val_transform)

	class_names = base_train_dataset.classes
	if not REQUIRED_CLASSES.issubset(set(class_names)):
		raise ValueError(
			f"Expected class folders {sorted(REQUIRED_CLASSES)}. Found: {class_names}"
		)

	num_samples = len(base_train_dataset)
	train_indices, val_indices = _stratified_split_indices(base_train_dataset.targets, config.train_split, config.seed)

	train_subset = Subset(base_train_dataset, train_indices)
	val_subset = Subset(base_val_dataset, val_indices)
	train_targets = _targets_for_indices(base_train_dataset.targets, train_indices)
	val_targets = _targets_for_indices(base_train_dataset.targets, val_indices)
	sampler = None
	if config.use_balanced_sampler:
		sampler = _build_balanced_sampler(train_targets, len(class_names), config.seed)

	train_loader = DataLoader(
		train_subset,
		batch_size=config.batch_size,
		shuffle=sampler is None,
		sampler=sampler,
		num_workers=config.num_workers,
		pin_memory=torch.cuda.is_available(),
	)
	val_loader = DataLoader(
		val_subset,
		batch_size=config.batch_size,
		shuffle=False,
		num_workers=config.num_workers,
		pin_memory=torch.cuda.is_available(),
	)

	return train_loader, val_loader, class_names, base_train_dataset.class_to_idx, train_targets, val_targets, num_samples


def normalize_architecture_name(architecture: str) -> str:
	normalized = architecture.lower().replace("-", "_")
	if normalized in {"mobilenet", "mobilenetv2"}:
		return "mobilenet_v2"
	if normalized in {"resnet", "resnet_18"}:
		return "resnet18"
	if normalized not in {"mobilenet_v2", "resnet18"}:
		raise ValueError("Supported architectures are: resnet18, mobilenet_v2")
	return normalized


def build_model(
	device: torch.device,
	num_classes: int,
	architecture: str = "resnet18",
	dropout: float = 0.3,
) -> nn.Module:
	architecture = normalize_architecture_name(architecture)

	if architecture == "resnet18":
		weights = models.ResNet18_Weights.DEFAULT
		model = models.resnet18(weights=weights)
		in_features = model.fc.in_features
		model.fc = nn.Sequential(
			nn.Dropout(p=dropout),
			nn.Linear(in_features, num_classes),
		)
	elif architecture == "mobilenet_v2":
		weights = models.MobileNet_V2_Weights.DEFAULT
		model = models.mobilenet_v2(weights=weights)
		in_features = model.classifier[1].in_features
		model.classifier = nn.Sequential(
			nn.Dropout(p=dropout),
			nn.Linear(in_features, num_classes),
		)

	model.to(device)
	return model


def _set_requires_grad(module: nn.Module, value: bool) -> None:
	for param in module.parameters():
		param.requires_grad = value


def freeze_backbone(model: nn.Module) -> None:
	_set_requires_grad(model, False)
	if hasattr(model, "classifier"):
		_set_requires_grad(model.classifier, True)
	elif hasattr(model, "fc"):
		_set_requires_grad(model.fc, True)


def unfreeze_top_backbone_layers(model: nn.Module, top_fraction: float = 0.25) -> None:
	_set_requires_grad(model, False)

	if hasattr(model, "features"):
		blocks = list(model.features.children())
		unfreeze_from = max(0, int(len(blocks) * (1.0 - top_fraction)))
		for block in blocks[unfreeze_from:]:
			_set_requires_grad(block, True)
		_set_requires_grad(model.classifier, True)
	elif all(hasattr(model, name) for name in ("layer1", "layer2", "layer3", "layer4", "fc")):
		stages = [model.layer1, model.layer2, model.layer3, model.layer4]
		num_unfrozen = max(1, int(round(len(stages) * top_fraction)))
		for stage in stages[-num_unfrozen:]:
			_set_requires_grad(stage, True)
		_set_requires_grad(model.fc, True)
	else:
		_set_requires_grad(model, True)


def compute_class_weights(targets: List[int], num_classes: int, device: torch.device) -> torch.Tensor:
	counts = torch.bincount(torch.tensor(targets, dtype=torch.long), minlength=num_classes).float()

	if torch.any(counts == 0):
		raise ValueError(f"At least one class has zero samples in training split: {counts.tolist()}")

	weights = counts.sum() / (num_classes * counts)
	return weights.to(device)


def summarize_metrics(running_loss: float, confusion: torch.Tensor) -> Dict[str, object]:
	num_classes = int(confusion.shape[0])
	total = int(confusion.sum().item())
	correct = int(torch.trace(confusion).item())
	accuracy = correct / max(total, 1)
	precision_per_class = []
	recall_per_class = []
	f1_per_class = []
	for class_idx in range(num_classes):
		tp = int(confusion[class_idx, class_idx].item())
		fp = int(confusion[:, class_idx].sum().item()) - tp
		fn = int(confusion[class_idx, :].sum().item()) - tp
		precision = tp / max(tp + fp, 1)
		recall = tp / max(tp + fn, 1)
		f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
		precision_per_class.append(precision)
		recall_per_class.append(recall)
		f1_per_class.append(f1)

	avg_loss = running_loss / max(total, 1)

	return {
		"total": total,
		"loss": avg_loss,
		"accuracy": accuracy,
		"macro_precision": float(sum(precision_per_class) / len(precision_per_class)),
		"macro_recall": float(sum(recall_per_class) / len(recall_per_class)),
		"macro_f1": float(sum(f1_per_class) / len(f1_per_class)),
		"balanced_accuracy": float(sum(recall_per_class) / len(recall_per_class)),
		"per_class_precision": precision_per_class,
		"per_class_recall": recall_per_class,
		"per_class_f1": f1_per_class,
		"confusion_matrix": confusion.tolist(),
	}


def evaluate(
	model: nn.Module,
	loader: DataLoader,
	criterion: nn.Module,
	num_classes: int,
	device: torch.device,
) -> Dict[str, object]:
	model.eval()
	running_loss = 0.0
	confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

	with torch.no_grad():
		for images, labels in loader:
			images = images.to(device)
			targets = labels.to(device)

			logits = model(images)
			loss = criterion(logits, targets)
			running_loss += loss.item() * images.size(0)

			preds = torch.argmax(logits, dim=1)
			for target, pred in zip(targets.view(-1).cpu().tolist(), preds.view(-1).cpu().tolist()):
				confusion[int(target), int(pred)] += 1

	return summarize_metrics(running_loss, confusion)


def train_one_epoch(
	model: nn.Module,
	loader: DataLoader,
	criterion: nn.Module,
	optimizer: torch.optim.Optimizer,
	num_classes: int,
	device: torch.device,
) -> Dict[str, object]:
	model.train()
	running_loss = 0.0
	confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

	for images, labels in loader:
		images = images.to(device)
		targets = labels.to(device)

		optimizer.zero_grad(set_to_none=True)
		logits = model(images)
		loss = criterion(logits, targets)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
		optimizer.step()

		batch_size = images.size(0)
		running_loss += loss.item() * batch_size

		preds = torch.argmax(logits.detach(), dim=1)
		for target, pred in zip(targets.view(-1).cpu().tolist(), preds.view(-1).cpu().tolist()):
			confusion[int(target), int(pred)] += 1

	return summarize_metrics(running_loss, confusion)


def plot_training_curves(history: Dict[str, List[float]], out_path: Path) -> None:
	epochs = range(1, len(history["train_loss"]) + 1)

	plt.figure(figsize=(14, 4))

	plt.subplot(1, 3, 1)
	plt.plot(epochs, history["train_loss"], label="Train Loss")
	plt.plot(epochs, history["val_loss"], label="Val Loss")
	plt.xlabel("Epoch")
	plt.ylabel("Loss")
	plt.title("Loss Curve")
	plt.legend()

	plt.subplot(1, 3, 2)
	plt.plot(epochs, history["train_acc"], label="Train Acc")
	plt.plot(epochs, history["val_acc"], label="Val Acc")
	plt.xlabel("Epoch")
	plt.ylabel("Accuracy")
	plt.title("Accuracy Curve")
	plt.legend()

	plt.subplot(1, 3, 3)
	plt.plot(epochs, history["train_f1"], label="Train Macro F1")
	plt.plot(epochs, history["val_f1"], label="Val Macro F1")
	plt.xlabel("Epoch")
	plt.ylabel("Macro F1")
	plt.title("Macro F1 Curve")
	plt.legend()

	plt.tight_layout()
	plt.savefig(out_path, dpi=200)
	plt.close()


def print_metrics(prefix: str, metrics: Dict[str, object]) -> None:
	print(
		f"{prefix} | "
		f"loss={float(metrics['loss']):.4f}, "
		f"acc={float(metrics['accuracy']):.4f}, "
		f"macro_f1={float(metrics['macro_f1']):.4f}, "
		f"macro_precision={float(metrics['macro_precision']):.4f}, "
		f"macro_recall={float(metrics['macro_recall']):.4f}, "
		f"balanced_acc={float(metrics['balanced_accuracy']):.4f}"
	)


def print_per_class_metrics(class_names: List[str], metrics: Dict[str, object]) -> None:
	precision = metrics["per_class_precision"]
	recall = metrics["per_class_recall"]
	f1 = metrics["per_class_f1"]
	print("Per-class metrics:")
	for idx, class_name in enumerate(class_names):
		print(
			f"  {class_name}: "
			f"precision={float(precision[idx]):.4f}, "
			f"recall={float(recall[idx]):.4f}, "
			f"f1={float(f1[idx]):.4f}"
		)


def save_class_metadata(
	output_dir: str,
	class_names: List[str],
	class_to_idx: Dict[str, int],
	config: Config,
	best_epoch: int = None,
	best_metric: float = None,
) -> None:
	metadata_path = Path(output_dir) / "class_metadata.json"
	payload = {
		"class_names": class_names,
		"class_to_idx": class_to_idx,
		"architecture": normalize_architecture_name(config.architecture),
		"image_size": config.image_size,
		"dropout": config.dropout,
	}
	if best_epoch is not None:
		payload["best_epoch"] = best_epoch
	if best_metric is not None:
		payload["best_macro_f1"] = best_metric
	with metadata_path.open("w", encoding="utf-8") as f:
		json.dump(payload, f, indent=2)


def load_model_metadata(model_path: str) -> Dict[str, object]:
	metadata_path = Path(model_path).resolve().parent / "class_metadata.json"
	if metadata_path.exists():
		with metadata_path.open("r", encoding="utf-8") as f:
			return json.load(f)
	return {}


def load_class_metadata(model_path: str) -> List[str]:
	data = load_model_metadata(model_path)
	class_names = data.get("class_names")
	if isinstance(class_names, list) and class_names:
		return class_names
	return sorted(REQUIRED_CLASSES)


def infer_checkpoint_architecture(state_dict: Dict[str, torch.Tensor]) -> str:
	if "fc.1.weight" in state_dict or "fc.weight" in state_dict:
		return "resnet18"
	if "classifier.1.weight" in state_dict:
		return "mobilenet_v2"
	raise ValueError("Could not infer model architecture from checkpoint.")


def infer_num_classes(state_dict: Dict[str, torch.Tensor]) -> int:
	for key in ("fc.1.weight", "fc.weight", "classifier.1.weight"):
		if key in state_dict:
			return int(state_dict[key].shape[0])
	raise ValueError("Could not infer number of classes from checkpoint.")


def is_better_checkpoint(
	metrics: Dict[str, object],
	best_score: float,
	best_accuracy: float,
	best_loss: float,
) -> bool:
	score = float(metrics["macro_f1"])
	accuracy = float(metrics["accuracy"])
	loss = float(metrics["loss"])
	if score > best_score + 1e-8:
		return True
	if abs(score - best_score) <= 1e-8 and accuracy > best_accuracy + 1e-8:
		return True
	if abs(score - best_score) <= 1e-8 and abs(accuracy - best_accuracy) <= 1e-8 and loss < best_loss:
		return True
	return False


def save_training_metrics(
	output_dir: str,
	config: Config,
	class_names: List[str],
	history: Dict[str, List[float]],
	best_epoch: int,
	final_metrics: Dict[str, object],
) -> Path:
	metrics_path = Path(output_dir) / "training_metrics.json"
	payload = {
		"config": config.__dict__,
		"class_names": class_names,
		"best_epoch": best_epoch,
		"history": history,
		"best_validation_metrics": final_metrics,
	}
	with metrics_path.open("w", encoding="utf-8") as f:
		json.dump(payload, f, indent=2)
	return metrics_path


def save_checkpoint(state_dict: Dict[str, torch.Tensor], path: Path, retries: int = 5) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp_path = path.with_name(f"{path.name}.tmp")
	last_error = None
	for attempt in range(1, retries + 1):
		try:
			torch.save(state_dict, tmp_path)
			os.replace(tmp_path, path)
			return
		except (OSError, RuntimeError) as exc:
			last_error = exc
			if tmp_path.exists():
				try:
					tmp_path.unlink()
				except OSError:
					pass
			if attempt < retries:
				time.sleep(1.0)
	raise RuntimeError(f"Could not save checkpoint to {path}") from last_error


def run_training(config: Config) -> None:
	set_seed(config.seed)
	os.makedirs(config.output_dir, exist_ok=True)
	config.architecture = normalize_architecture_name(config.architecture)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Using device: {device}")

	train_loader, val_loader, class_names, class_to_idx, train_targets, val_targets, num_samples = make_data_loaders(config)
	num_classes = len(class_names)
	train_counts = torch.bincount(torch.tensor(train_targets), minlength=num_classes).tolist()
	val_counts = torch.bincount(torch.tensor(val_targets), minlength=num_classes).tolist()
	print(
		f"Total images: {num_samples} | Train batches: {len(train_loader)} | "
		f"Val batches: {len(val_loader)}"
	)
	print(f"Architecture: {config.architecture} | Image size: {config.image_size}")
	print(f"Train class counts: {dict(zip(class_names, train_counts))}")
	print(f"Val class counts: {dict(zip(class_names, val_counts))}")

	model = build_model(device, num_classes, architecture=config.architecture, dropout=config.dropout)
	freeze_backbone(model)

	class_weights = compute_class_weights(train_targets, num_classes, device)
	criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.label_smoothing)

	history: Dict[str, List[float]] = {
		"train_loss": [],
		"val_loss": [],
		"train_acc": [],
		"val_acc": [],
		"train_f1": [],
		"val_f1": [],
	}

	best_score = -1.0
	best_val_acc = -1.0
	best_val_loss = float("inf")
	best_epoch = 0
	best_state = copy.deepcopy(model.state_dict())
	best_path = Path(config.output_dir) / "best_model.pth"
	final_path = Path(config.output_dir) / "final_model.pth"

	initial_phase_epochs = max(1, int(config.num_epochs * 0.35))
	fine_tune_phase_epochs = max(1, config.num_epochs - initial_phase_epochs)

	early_stop_counter = 0

	optimizer = AdamW(
		filter(lambda p: p.requires_grad, model.parameters()),
		lr=config.learning_rate,
		weight_decay=config.weight_decay,
	)
	scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

	current_epoch = 0

	print("\nPhase 1: Train classifier head with frozen backbone")
	for _ in range(initial_phase_epochs):
		current_epoch += 1
		train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, num_classes, device)
		val_metrics = evaluate(model, val_loader, criterion, num_classes, device)
		scheduler.step(float(val_metrics["loss"]))

		history["train_loss"].append(float(train_metrics["loss"]))
		history["val_loss"].append(float(val_metrics["loss"]))
		history["train_acc"].append(float(train_metrics["accuracy"]))
		history["val_acc"].append(float(val_metrics["accuracy"]))
		history["train_f1"].append(float(train_metrics["macro_f1"]))
		history["val_f1"].append(float(val_metrics["macro_f1"]))

		print_metrics(f"Epoch {current_epoch}/{config.num_epochs} Train", train_metrics)
		print_metrics(f"Epoch {current_epoch}/{config.num_epochs} Val", val_metrics)

		if is_better_checkpoint(val_metrics, best_score, best_val_acc, best_val_loss):
			best_score = float(val_metrics["macro_f1"])
			best_val_acc = float(val_metrics["accuracy"])
			best_val_loss = float(val_metrics["loss"])
			best_epoch = current_epoch
			best_state = copy.deepcopy(model.state_dict())
			save_checkpoint(best_state, best_path)
			early_stop_counter = 0
		else:
			early_stop_counter += 1
			if early_stop_counter >= config.patience:
				print("Early stopping triggered during phase 1.")
				break

	if current_epoch < config.num_epochs:
		print("\nPhase 2: Fine-tune top 50% backbone layers")
		unfreeze_top_backbone_layers(model, top_fraction=0.50)
		early_stop_counter = 0

		optimizer = AdamW(
			filter(lambda p: p.requires_grad, model.parameters()),
			lr=config.fine_tune_lr,
			weight_decay=config.weight_decay,
		)
		scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

		for _ in range(fine_tune_phase_epochs):
			if current_epoch >= config.num_epochs:
				break

			current_epoch += 1
			train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, num_classes, device)
			val_metrics = evaluate(model, val_loader, criterion, num_classes, device)
			scheduler.step(float(val_metrics["loss"]))

			history["train_loss"].append(float(train_metrics["loss"]))
			history["val_loss"].append(float(val_metrics["loss"]))
			history["train_acc"].append(float(train_metrics["accuracy"]))
			history["val_acc"].append(float(val_metrics["accuracy"]))
			history["train_f1"].append(float(train_metrics["macro_f1"]))
			history["val_f1"].append(float(val_metrics["macro_f1"]))

			print_metrics(f"Epoch {current_epoch}/{config.num_epochs} Train", train_metrics)
			print_metrics(f"Epoch {current_epoch}/{config.num_epochs} Val", val_metrics)

			if is_better_checkpoint(val_metrics, best_score, best_val_acc, best_val_loss):
				best_score = float(val_metrics["macro_f1"])
				best_val_acc = float(val_metrics["accuracy"])
				best_val_loss = float(val_metrics["loss"])
				best_epoch = current_epoch
				best_state = copy.deepcopy(model.state_dict())
				save_checkpoint(best_state, best_path)
				early_stop_counter = 0
			else:
				early_stop_counter += 1
				if early_stop_counter >= config.patience:
					print("Early stopping triggered during fine-tuning.")
					break

	model.load_state_dict(best_state)
	save_checkpoint(model.state_dict(), final_path)

	final_metrics = evaluate(model, val_loader, criterion, num_classes, device)
	print("\nBest validation metrics")
	print(f"Best epoch: {best_epoch}")
	print_metrics("Val", final_metrics)
	print_per_class_metrics(class_names, final_metrics)
	print("Confusion matrix (rows=true, cols=pred):")
	for row in final_metrics["confusion_matrix"]:
		print(row)

	curves_path = Path(config.output_dir) / "training_curves.png"
	plot_training_curves(history, curves_path)
	save_class_metadata(config.output_dir, class_names, class_to_idx, config, best_epoch, best_score)
	metrics_path = save_training_metrics(config.output_dir, config, class_names, history, best_epoch, final_metrics)

	print(f"Saved best checkpoint to: {best_path}")
	print(f"Saved final model to: {final_path}")
	print(f"Saved training curves to: {curves_path}")
	print(f"Saved metrics to: {metrics_path}")


def _build_inference_transform(image_size: int = 224) -> transforms.Compose:
	return transforms.Compose(
		[
			PadToSquare(fill=255),
			transforms.Resize((image_size, image_size)),
			transforms.ToTensor(),
			transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
		]
	)


def load_model(model_path: str, device: str = None) -> Tuple[nn.Module, torch.device]:
	global _INFERENCE_MODEL, _INFERENCE_DEVICE, _INFERENCE_CLASS_NAMES, _INFERENCE_IMAGE_SIZE

	if device is None:
		device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	else:
		device_obj = torch.device(device)

	state_dict = torch.load(model_path, map_location=device_obj)
	metadata = load_model_metadata(model_path)
	architecture = infer_checkpoint_architecture(state_dict)
	num_classes = infer_num_classes(state_dict)
	dropout = float(metadata.get("dropout", 0.3))
	model = build_model(device_obj, num_classes, architecture=architecture, dropout=dropout)
	model.load_state_dict(state_dict)
	model.eval()
	_INFERENCE_MODEL = model
	_INFERENCE_DEVICE = device_obj
	_INFERENCE_CLASS_NAMES = load_class_metadata(model_path)
	_INFERENCE_IMAGE_SIZE = int(metadata.get("image_size", 224 if architecture == "mobilenet_v2" else 256))
	return model, device_obj


def predict_image(
	image_path: str,
	model: nn.Module = None,
	device: torch.device = None,
	threshold: float = 0.5,
	return_probs: bool = False,
) -> Tuple[str, float]:
	global _INFERENCE_MODEL, _INFERENCE_DEVICE, _INFERENCE_IMAGE_SIZE

	if model is None:
		if _INFERENCE_MODEL is None or _INFERENCE_DEVICE is None:
			raise ValueError("Model is not loaded. Call load_model(path) first.")
		model = _INFERENCE_MODEL
		device = _INFERENCE_DEVICE
	elif device is None:
		device = next(model.parameters()).device

	transform = _build_inference_transform(_INFERENCE_IMAGE_SIZE)
	image = Image.open(image_path).convert("RGB")
	tensor = transform(image).unsqueeze(0).to(device)

	with torch.no_grad():
		logits = model(tensor)
		probabilities = torch.softmax(logits, dim=1).squeeze(0)
		pred_idx = int(torch.argmax(probabilities).item())

	class_names = _INFERENCE_CLASS_NAMES or sorted(REQUIRED_CLASSES)
	label = class_names[pred_idx].upper()
	confidence = float(probabilities[pred_idx].item())
	if return_probs:
		prob_map = {class_names[idx].upper(): float(probabilities[idx].item()) for idx in range(len(class_names))}
		return label, confidence, prob_map
	return label, confidence


def parse_args() -> Config:
	parser = argparse.ArgumentParser(description="Train a 3-class FV loop/table classifier")
	parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
	parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
	parser.add_argument("--architecture", type=str, default="resnet18", choices=["resnet18", "mobilenet_v2"])
	parser.add_argument("--image_size", type=int, default=256)
	parser.add_argument("--batch_size", type=int, default=16)
	parser.add_argument("--num_epochs", type=int, default=40)
	parser.add_argument("--learning_rate", type=float, default=3e-4)
	parser.add_argument("--fine_tune_lr", type=float, default=3e-5)
	parser.add_argument("--weight_decay", type=float, default=1e-4)
	parser.add_argument("--label_smoothing", type=float, default=0.05)
	parser.add_argument("--dropout", type=float, default=0.3)
	parser.add_argument("--patience", type=int, default=8)
	parser.add_argument("--train_split", type=float, default=0.8)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num_workers", type=int, default=0)
	parser.add_argument("--use_balanced_sampler", action=argparse.BooleanOptionalAction, default=True)

	args = parser.parse_args()
	return Config(
		data_dir=args.data_dir,
		output_dir=args.output_dir,
		architecture=args.architecture,
		image_size=args.image_size,
		batch_size=args.batch_size,
		num_epochs=args.num_epochs,
		learning_rate=args.learning_rate,
		fine_tune_lr=args.fine_tune_lr,
		weight_decay=args.weight_decay,
		label_smoothing=args.label_smoothing,
		dropout=args.dropout,
		patience=args.patience,
		train_split=args.train_split,
		seed=args.seed,
		num_workers=args.num_workers,
		use_balanced_sampler=args.use_balanced_sampler,
	)


if __name__ == "__main__":
	cfg = parse_args()
	run_training(cfg)
