from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from inference_app.modeling import (
    CheckpointError,
    FoodCNN,
    detect_architecture,
    discover_checkpoints,
    format_class_name,
    inspect_checkpoint,
    load_model,
    predict,
)


def test_discover_checkpoints_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.pth").touch()
    (tmp_path / "a.pt").touch()
    (tmp_path / "notes.txt").touch()

    assert [path.name for path in discover_checkpoints(tmp_path)] == ["a.pt", "b.pth"]


def test_detect_architecture() -> None:
    assert detect_architecture(
        {"features.0.0.weight": torch.zeros(96, 3, 4, 4)}
    ) == "convnext_small"
    assert detect_architecture(
        {"features.0.weight": torch.zeros(32, 3, 5, 5)}
    ) == "food_cnn"
    with pytest.raises(CheckpointError, match="Unsupported model architecture"):
        detect_architecture({"unknown": torch.zeros(1)})


def test_foodcnn_checkpoint_loads_and_predicts(tmp_path: Path) -> None:
    classes = ["apple_pie", "pizza", "sushi"]
    checkpoint_path = tmp_path / "foodcnn.pt"
    torch.save(
        {
            "model_state_dict": FoodCNN(len(classes)).state_dict(),
            "classes": classes,
            "image_size": 64,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.25, 0.25, 0.25],
            "epoch": 3,
            "val_top1": 0.75,
        },
        checkpoint_path,
    )

    summary = inspect_checkpoint(checkpoint_path)
    assert summary.architecture == "food_cnn"
    assert summary.validation_percent == pytest.approx(75.0)

    loaded = load_model(checkpoint_path, "cpu")
    predictions = predict(loaded, Image.new("RGB", (80, 60), "orange"), top_k=2)

    assert len(predictions) == 2
    assert predictions[0].probability >= predictions[1].probability
    assert all(item.class_name in classes for item in predictions)


def test_format_class_name() -> None:
    assert format_class_name("spaghetti_carbonara") == "Spaghetti Carbonara"
