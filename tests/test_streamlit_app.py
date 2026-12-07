from __future__ import annotations

from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from inference_app.modeling import FoodCNN


def test_app_selects_image_and_runs_prediction(
    tmp_path: Path, monkeypatch
) -> None:
    classes = ["apple_pie", "pizza", "sushi"]
    torch.save(
        {
            "model_state_dict": FoodCNN(len(classes)).state_dict(),
            "classes": classes,
            "image_size": 64,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.25, 0.25, 0.25],
            "epoch": 1,
            "val_top1": 0.5,
        },
        tmp_path / "test_foodcnn.pt",
    )
    monkeypatch.setenv("FOOD101_MODEL_DIR", str(tmp_path))

    image_bytes = BytesIO()
    Image.new("RGB", (80, 60), "orange").save(image_bytes, format="PNG")

    app_path = Path(__file__).parents[1] / "inference_app" / "streamlit_app.py"
    app = AppTest.from_file(app_path, default_timeout=20).run()
    assert not app.exception
    selected_value = app.selectbox(key="selected_checkpoint").value
    assert isinstance(selected_value, str)
    assert selected_value.startswith("test_foodcnn")

    app.file_uploader(key="image_upload").upload(
        "food.png", image_bytes.getvalue()
    ).run()
    assert not app.exception

    app.button(key="run_prediction").click().run()
    assert not app.exception
    assert app.metric[0].label == "Top prediction"
    assert len(app.progress) == len(classes)
