"""Streamlit GUI for Food-101 image classification."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from inference_app.modeling import (
    CheckpointError,
    CheckpointSummary,
    configured_model_dir,
    discover_checkpoints,
    inspect_checkpoint,
    load_model,
    predict,
)

st.set_page_config(
    page_title="Food-101 model inference",
    page_icon=":material/restaurant:",
    layout="wide",
)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_summary(path: str, modified_ns: int) -> CheckpointSummary:
    del modified_ns
    return inspect_checkpoint(path)


@st.cache_resource(max_entries=1, show_spinner=False)
def cached_model(path: str, modified_ns: int, device: str):
    del modified_ns
    return load_model(path, device)


def checkpoint_summaries(paths: list[Path]) -> tuple[list[CheckpointSummary], list[str]]:
    summaries: list[CheckpointSummary] = []
    errors: list[str] = []
    for path in paths:
        try:
            summaries.append(cached_summary(str(path), path.stat().st_mtime_ns))
        except (CheckpointError, OSError, RuntimeError) as exc:
            errors.append(f"{path.name}: {exc}")
    return summaries, errors


st.title("Food-101 image classifier")
st.caption(
    "Choose a trained checkpoint, upload a food photo, and run a ranked prediction."
)

with st.sidebar:
    st.header("Inference settings")
    model_directory = st.text_input(
        "Checkpoint directory",
        value=str(configured_model_dir()),
        help="Folder containing .pt or .pth checkpoint files.",
        key="model_directory",
    )
    available_devices = ["Auto", "CPU"]
    if torch.cuda.is_available():
        available_devices.append("CUDA")
    device_choice = st.segmented_control(
        "Compute device",
        available_devices,
        default="Auto",
        key="device_choice",
    )
    top_k = st.slider(
        "Number of predictions",
        min_value=1,
        max_value=10,
        value=5,
        key="top_k",
    )
    st.caption("Checkpoints are loaded with tensor-only safe loading and are not uploaded.")

checkpoint_paths = discover_checkpoints(model_directory)
summaries, checkpoint_errors = checkpoint_summaries(checkpoint_paths)

for error in checkpoint_errors:
    st.warning(error, title="Skipped checkpoint")

if not summaries:
    st.warning(
        "No compatible checkpoints were found. Copy the two .pt files into "
        f"`{Path(model_directory)}` or enter the folder that already contains them.",
        title="Models required",
    )
    st.stop()

summary_by_name = {summary.display_name: summary for summary in summaries}
selected_name = st.selectbox(
    "Model checkpoint",
    options=list(summary_by_name),
    key="selected_checkpoint",
)
selected = summary_by_name[selected_name]

metadata = st.container(horizontal=True)
metadata.badge(selected.architecture_label, icon=":material/memory:")
metadata.badge(selected.kind.capitalize(), icon=":material/save:")
if selected.epoch is not None:
    metadata.badge(f"Epoch {selected.epoch}", icon=":material/event_repeat:")
if selected.validation_percent is not None:
    metadata.badge(
        f"Validation {selected.validation_percent:.2f}%",
        icon=":material/verified:",
    )

uploaded_image = st.file_uploader(
    "Food image",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Choose a JPG, PNG, WebP, or BMP image up to the configured upload limit.",
    key="image_upload",
)

if uploaded_image is None:
    st.info("Choose an image to enable prediction.", title="Ready for an image")
    st.stop()

try:
    image = Image.open(uploaded_image)
    image.load()
except (UnidentifiedImageError, OSError) as exc:
    st.error(f"The selected file is not a readable image: {exc}", title="Invalid image")
    st.stop()

image_column, result_column = st.columns([1, 1], gap="large")
with image_column:
    st.subheader("Selected image")
    st.image(
        image,
        caption=uploaded_image.name,
        alt="Food photo selected for classification",
        width="stretch",
    )

with result_column:
    st.subheader("Prediction")
    run_prediction = st.button(
        "Run prediction",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
        key="run_prediction",
    )
    if run_prediction:
        with st.skeleton(height=320):
            try:
                loaded = cached_model(
                    str(selected.path),
                    selected.path.stat().st_mtime_ns,
                    str(device_choice or "Auto").lower(),
                )
                predictions = predict(loaded, image, int(top_k))
            except (CheckpointError, OSError, RuntimeError, ValueError) as exc:
                st.error(str(exc), title="Prediction failed")
            else:
                best = predictions[0]
                st.metric(
                    "Top prediction",
                    best.label,
                    f"{best.probability:.1%} confidence",
                    delta_color="off",
                )
                for rank, item in enumerate(predictions, start=1):
                    st.progress(
                        item.probability,
                        text=f"{rank}. {item.label} — {item.probability:.1%}",
                    )
                st.caption(
                    f"Ran on {loaded.device.type.upper()} with {loaded.summary.architecture_label}."
                )
    else:
        st.info(
            "The model loads only after you click the button; later runs reuse the cached model.",
            title="Ready to classify",
        )
