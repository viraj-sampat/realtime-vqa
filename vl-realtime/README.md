````markdown
# VL Realtime (Bounding Boxes + Scene Captioning)

Real-time vision pipeline with:
- **Bounding boxes** `config/default.yaml`: runtime config (device, thresholds, UI toggles)
* `config/models.yaml`: model choices/weights; defaults:
  * Detection backend: `yolo_v8` with `yolov8s.pt` (switch to `qwen_vl` for zero-shot boxes)
  * Captioner backend: `blip` with `Salesforce/blip-image-captioning-base`
  * VQA backend: `qwenvl` with `Qwen/Qwen2-VL-2B-Instruct` (optional `blip_vqa`)
  * Segmenter backend: `sam_v1` with `sam_vit_b_01ec64.pth` (optional `sam2`, or disable with CLI flag)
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

### Runtime Model Options

The CLI for both the local app (python -m src.app) and the server (python -m src.server.api) accepts optional backend overrides so you can mix and match components without editing YAML.
Valid choices are defined in config/models.yaml:

- Detectors: yolo_v8, qwen_vl
- Captioners: blip
- VQA / chat: qwenvl, blip_vqa
- Segmenters: sam2, sam_v1, none (disables masks)

Default combination: detector yolo_v8 + captioner blip + VQA qwenvl + segmenter sam_v1 (masks enabled).

Examples:
    python -m src.app --detector-backend qwen_vl --segmenter-backend none
    python -m src.server.api --vqa-backend blip_vqa --detector-backend yolo_v8
