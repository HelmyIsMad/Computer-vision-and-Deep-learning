"""Model discovery, loading, preprocessing, and prediction for Food-101."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from PIL import Image, ImageOps
from torch import Tensor, nn
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = APP_DIR / "models"
CLASS_NAMES_PATH = APP_DIR / "food101_classes.json"
SUPPORTED_CHECKPOINT_SUFFIXES = {".pt", ".pth"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FOOD101_MEAN = (0.545222, 0.443671, 0.343623)
FOOD101_STD = (0.269515, 0.271854, 0.276532)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing required or supported content."""


@dataclass(frozen=True)
class CheckpointSummary:
    """Small, display-friendly description of a checkpoint."""

    path: Path
    architecture: str
    epoch: int | None
    validation_accuracy: float | None
    kind: str
    num_classes: int

    @property
    def architecture_label(self) -> str:
        return {
            "convnext_small": "ConvNeXt-Small",
            "food_cnn": "FoodCNN",
        }.get(self.architecture, self.architecture)

    @property
    def validation_percent(self) -> float | None:
        if self.validation_accuracy is None:
            return None
        value = float(self.validation_accuracy)
        return value * 100.0 if value <= 1.0 else value

    @property
    def display_name(self) -> str:
        details = [self.architecture_label, self.kind]
        if self.epoch is not None:
            details.append(f"epoch {self.epoch}")
        if self.validation_percent is not None:
            details.append(f"val {self.validation_percent:.2f}%")
        return f"{self.path.stem} · " + " · ".join(details)


@dataclass(frozen=True)
class LoadedModel:
    """An inference-ready model and its matching metadata."""

    model: nn.Module
    classes: tuple[str, ...]
    transform: transforms.Compose
    device: torch.device
    summary: CheckpointSummary


@dataclass(frozen=True)
class Prediction:
    """A single ranked class prediction."""

    class_name: str
    probability: float

    @property
    def label(self) -> str:
        return format_class_name(self.class_name)


class FoodCNN(nn.Module):
    """Custom CNN architecture used by the repository training notebooks."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]
        in_channels = 32
        for out_channels in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(
                        out_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.features(images))


def configured_model_dir() -> Path:
    """Return the model directory configured by env or the project default."""

    configured = os.environ.get("FOOD101_MODEL_DIR")
    return Path(configured).expanduser() if configured else DEFAULT_MODEL_DIR


def discover_checkpoints(model_dir: str | Path) -> list[Path]:
    """Find supported checkpoint files in one directory."""

    directory = Path(model_dir).expanduser()
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_CHECKPOINT_SUFFIXES
        ),
        key=lambda path: path.name.lower(),
    )


def _torch_load(path: Path) -> Mapping[str, Any]:
    """Load tensor-only checkpoint content, memory-mapping when supported."""

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:  # pragma: no cover - compatibility with older supported PyTorch
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise CheckpointError(f"{path.name} is not a checkpoint dictionary.")
    return checkpoint


def _state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Tensor]:
    candidate = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(candidate, Mapping):
        raise CheckpointError("Checkpoint does not contain a model state dictionary.")
    state = {
        str(key).removeprefix("module."): value
        for key, value in candidate.items()
        if isinstance(value, Tensor)
    }
    if not state:
        raise CheckpointError("Checkpoint model state dictionary is empty.")
    return state


def detect_architecture(state: Mapping[str, Tensor]) -> str:
    """Detect one of the architectures trained in this repository."""

    first_conv = state.get("features.0.0.weight")
    if first_conv is not None and tuple(first_conv.shape) == (96, 3, 4, 4):
        return "convnext_small"

    first_conv = state.get("features.0.weight")
    if first_conv is not None and tuple(first_conv.shape) == (32, 3, 5, 5):
        return "food_cnn"

    raise CheckpointError(
        "Unsupported model architecture. Expected a repository FoodCNN or "
        "ConvNeXt-Small checkpoint."
    )


def _num_classes(state: Mapping[str, Tensor], architecture: str) -> int:
    classifier_key = "classifier.2.weight"
    classifier = state.get(classifier_key)
    if classifier is None or classifier.ndim != 2:
        raise CheckpointError(f"Missing expected tensor: {classifier_key}")
    return int(classifier.shape[0])


def _accuracy_from(checkpoint: Mapping[str, Any]) -> float | None:
    for key in ("val_top1", "best_val_top1", "best_val_accuracy"):
        value = checkpoint.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def inspect_checkpoint(path: str | Path) -> CheckpointSummary:
    """Read enough checkpoint metadata to populate the model selector."""

    checkpoint_path = Path(path)
    checkpoint = _torch_load(checkpoint_path)
    state = _state_dict(checkpoint)
    architecture = detect_architecture(state)
    summary = CheckpointSummary(
        path=checkpoint_path,
        architecture=architecture,
        epoch=int(checkpoint["epoch"]) if isinstance(checkpoint.get("epoch"), int) else None,
        validation_accuracy=_accuracy_from(checkpoint),
        kind="resumable" if "optimizer_state_dict" in checkpoint else "inference",
        num_classes=_num_classes(state, architecture),
    )
    del checkpoint, state
    gc.collect()
    return summary


def load_bundled_classes() -> tuple[str, ...]:
    values = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise CheckpointError("Bundled Food-101 class list is invalid.")
    return tuple(values)


def _classes_from(checkpoint: Mapping[str, Any], num_classes: int) -> tuple[str, ...]:
    embedded = checkpoint.get("classes")
    if isinstance(embedded, (list, tuple)) and all(
        isinstance(item, str) for item in embedded
    ):
        classes = tuple(embedded)
    else:
        classes = load_bundled_classes()
    if len(classes) != num_classes:
        raise CheckpointError(
            f"Checkpoint expects {num_classes} classes, but {len(classes)} labels are available."
        )
    return classes


def _build_model(architecture: str, num_classes: int) -> nn.Module:
    if architecture == "convnext_small":
        model = models.convnext_small(weights=None)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model
    if architecture == "food_cnn":
        return FoodCNN(num_classes)
    raise CheckpointError(f"Unsupported architecture: {architecture}")


def _build_transform(
    architecture: str, checkpoint: Mapping[str, Any]
) -> transforms.Compose:
    image_size = int(checkpoint.get("image_size", 224))
    if architecture == "convnext_small":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean = tuple(checkpoint.get("mean", FOOD101_MEAN))
        std = tuple(checkpoint.get("std", FOOD101_STD))

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def resolve_device(choice: str = "auto") -> torch.device:
    normalized = choice.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise CheckpointError("CUDA was selected, but no CUDA device is available.")
    if normalized not in {"cpu", "cuda"}:
        raise CheckpointError(f"Unsupported device selection: {choice}")
    return torch.device(normalized)


def load_model(path: str | Path, device_choice: str = "auto") -> LoadedModel:
    """Load a supported checkpoint and return an inference-ready model."""

    checkpoint_path = Path(path)
    checkpoint = _torch_load(checkpoint_path)
    state = _state_dict(checkpoint)
    architecture = detect_architecture(state)
    num_classes = _num_classes(state, architecture)
    classes = _classes_from(checkpoint, num_classes)
    transform = _build_transform(architecture, checkpoint)
    summary = CheckpointSummary(
        path=checkpoint_path,
        architecture=architecture,
        epoch=int(checkpoint["epoch"]) if isinstance(checkpoint.get("epoch"), int) else None,
        validation_accuracy=_accuracy_from(checkpoint),
        kind="resumable" if "optimizer_state_dict" in checkpoint else "inference",
        num_classes=num_classes,
    )

    device = resolve_device(device_choice)
    model = _build_model(architecture, num_classes)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    del checkpoint, state
    gc.collect()
    return LoadedModel(model, classes, transform, device, summary)


def predict(
    loaded: LoadedModel, image: Image.Image, top_k: int = 5
) -> tuple[Prediction, ...]:
    """Run inference and return descending class probabilities."""

    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    inputs = loaded.transform(prepared).unsqueeze(0).to(loaded.device)
    with torch.inference_mode():
        logits = loaded.model(inputs)
        probabilities = logits.softmax(dim=1)[0]
        scores, indices = probabilities.topk(min(top_k, len(loaded.classes)))
    return tuple(
        Prediction(loaded.classes[index], float(score))
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist())
    )


def format_class_name(class_name: str) -> str:
    return class_name.replace("_", " ").title()
