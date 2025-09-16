````markdown
# VL Realtime (Bounding Boxes + Scene Captioning)

Real-time vision pipeline with:
- **Bounding boxes** via Qwen2‑VL (VLM zero-shot detection)
- **Segmentation masks** via SAM 2.1 (or SAM v1 fallback)
- **Scene chat/Q&A** via Qwen2‑VL
- Optional **scene captioning** via BLIP
Runs locally with **OpenCV** overlay. Minimal **FastAPI** app for live video + chat. **No paid APIs**.

## Features
- Webcam or video file input
- YOLOv8 (Ultralytics) bounding boxes
- Scene caption via BLIP (local Hugging Face model)
- Real-time overlay with FPS HUD
- CUDA acceleration (tested with NVIDIA RTX 3070 Ti)
- Optional FastAPI service for `POST /infer`

## Quick Start

### 1) Create Conda env
```bash
conda env create -f environment.yml
conda activate vl-realtime
````

### 2) Install PyTorch with CUDA (RTX 3070 Ti)

Install using pip inside your conda environment (CUDA 12.4 wheels):

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
```

Note: Requires an NVIDIA driver that supports CUDA 12.4. If your driver is older, either update it or use a fallback (e.g., CPU-only wheels or older CUDA builds).

> If you lack CUDA drivers, you can fallback to CPU by skipping the command above (but it will be slow).

### 3) Install project dependencies

```bash
pip install -r requirements.txt
```

### 4) Verify install

```bash
python -c "import torch, torchvision, torchaudio, cv2; print('torch', torch.__version__, 'vision', torchvision.__version__, 'audio', torchaudio.__version__, 'cuda', torch.cuda.is_available())"
```

### 5) Run real-time app (ESC to quit)

```bash
python -m src.app --config config/default.yaml
```

### 6) Run API server (optional)

```bash
python -m src.server.api
# then open Swagger at http://localhost:8000/docs
```

## Config

* `config/default.yaml`: runtime config (device, thresholds, UI toggles)
* `config/models.yaml`: model choices/weights; defaults:
  * Detection: Qwen2‑VL 2B Instruct (`Qwen/Qwen2-VL-2B-Instruct`)
  * VQA chat: Qwen2‑VL 2B Instruct (`Qwen/Qwen2-VL-2B-Instruct`)
  * Optional caption: BLIP base (`Salesforce/blip-image-captioning-base`)
  * Segmentation: SAM 2.1 (requires local checkpoint), fallback SAM v1
  * VQA chat: Qwen2-VL 2B Instruct (`Qwen/Qwen2-VL-2B-Instruct`)

## Notes

* Everything runs locally, offline after the first model download.
* No API keys or paid services required.
* For better FPS, try:
  
  * Reduce detector refresh (frames) in `src/server/api.py` (search for `i % 5 == 0`)
  * Use smaller Qwen2‑VL model or switch back to YOLOv8 in `config/models.yaml` for boxes
  * Disable `visualize.show_masks` or limit mask refresh
  * Reduce caption refresh rate (see `src/pipeline.py`)

## Segmentation (SAM 2.1 or SAM v1)

This repo supports masks from Meta SAM 2.1 (preferred) with a fallback to SAM v1.

- Configure in `config/models.yaml` under `segmenter`:
  - `backend: "sam2"` for SAM 2.1 or `backend: "sam_v1"` for SAM v1
  - Set your local `checkpoint` path and (for SAM 2.1) the `model_cfg`
  - Toggle overlay via `visualize.show_masks`

Example (SAM 2.1):
```yaml
segmenter:
  backend: "sam2"
  sam2:
    checkpoint: "checkpoints/sam2.1_hiera_large.pt"
    model_cfg: "sam2_hiera_l.yaml"
    device: "auto"
    fp16: true
```

Fallback (SAM v1):
```yaml
segmenter:
  backend: "sam_v1"
  sam_v1:
    checkpoint: "checkpoints/sam_vit_h_4b8939.pth"
    model_type: "vit_h"
    device: "auto"
    fp16: true
```

Install notes:
- SAM v1 is installed automatically via `segment-anything` in `requirements.txt`.
- SAM 2.1 Python package may not be on PyPI; install from source if needed (e.g., `pip install git+https://github.com/facebookresearch/segment-anything-2`). Ensure your CUDA/driver setup matches its requirements.

## Troubleshooting

* **Video device not found**: update `webcam_index` in `config/default.yaml`.
* **Slow FPS**: lower `img_size`, use smaller YOLO weights, or upgrade GPU drivers.
* **CUDA not available**: reinstall PyTorch with the correct CUDA wheel; ensure NVIDIA drivers are installed.
* **Version mismatch (e.g., torchaudio requires torch==X.Y.Z)**: reinstall all three via pip with matching CUDA wheels:
  ```bash
  pip uninstall -y torch torchvision torchaudio
  pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
  ```
* **Conda/pip mixing causing conflicts (NumPy/Scipy/Numba)**: Avoid mixing conda-installed scientific packages with pip upgrades in the same env. Prefer this minimal env (from `environment.yml`) and install everything else with pip as shown above. If you see resolver warnings, remove legacy packages you don’t need (e.g., `conda remove scipy numba daal4py`) or create a fresh env.

## Docker (GPU)

Build and run the FastAPI server with GPU acceleration using NVIDIA Container Toolkit:

```bash
docker build -t vl-realtime ./vl-realtime
docker run --gpus all -p 8000:8000 vl-realtime
# open http://localhost:8000 to view video + chat
```

Notes:
- Image installs cu124 Torch wheels inside `python:3.11-slim` and requires a host GPU driver compatible with CUDA 12.4.
- For better cold-starts, you can persist HF cache: `-v hf:/root/.cache/huggingface`.

## License

MIT

```

---

> After generating files, run:
> 1) `conda env create -f environment.yml && conda activate vl-realtime`  
> 2) `pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0`  
> 3) `pip install -r requirements.txt`  
> 4) `python -m src.app` (ESC to quit)

Please generate all files exactly as specified and ensure the code is syntactically correct and runnable.
```
