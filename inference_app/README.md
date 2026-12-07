# Food-101 inference GUI

This Streamlit app discovers local PyTorch checkpoints, lets you choose a model and an image, and shows ranked Food-101 predictions. It supports both architectures trained in this repository:

- ConvNeXt-Small checkpoints, including inference-only and resumable checkpoints.
- The custom `FoodCNN` checkpoints from the CNN training notebooks.

Model weights are intentionally excluded from Git because the supplied files are approximately 189 MiB and 567 MiB.

## Set up

Use Python 3.10–3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r inference_app\requirements.txt
```

Copy the checkpoints into `inference_app/models/`:

```text
inference_app/models/
├── food101_convnext_small_best.pt
└── last_checkpoint.pt
```

You can keep them elsewhere and either enter that directory in the sidebar or set `FOOD101_MODEL_DIR` before starting the app.

## Run

```powershell
python -m streamlit run inference_app\streamlit_app.py
```

Open the local URL printed by Streamlit, select a checkpoint, choose a food image, and click **Run prediction**.

## Checkpoint handling

The loader uses PyTorch's `weights_only=True`, detects the repository architecture from tensor shapes, and loads only `model_state_dict` into the inference model. For `last_checkpoint.pt`, optimizer and scheduler state are ignored. ConvNeXt uses ImageNet normalization; FoodCNN uses checkpoint preprocessing metadata when available and the training dataset statistics as a fallback.
