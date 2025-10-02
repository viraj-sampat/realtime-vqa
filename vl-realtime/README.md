# VL Realtime - YOLOE + SmolVLM2

Real-time multimodal pipeline that pairs **Ultralytics YOLOE** for detection + segmentation with **SmolVLM2** for vision-language question answering. Everything runs locally once model weights are downloaded.

- Prompt-free YOLOE tracking is idle by default; toggle it on or off from the web UI or by asking the chat.
- Ask SmolVLM2 about the live scene and drive YOLOE via natural language ("detect the person", "track the red cup").
- Segmentation masks come directly from YOLOE, so no SAM dependency is required.

## Project Layout

```
config/
  default.yaml   # runtime source + visualization settings
  models.yaml    # detector + VQA model weights / defaults
src/
  app.py         # desktop (OpenCV) UI
  pipeline.py    # realtime loop backing app.py
  server/api.py  # FastAPI service + web UI
  detector/yolo_e.py
  caption/smolvlm2.py
  nlp/intent.py  # lightweight intent parsing for chat commands
```

## Setup

1. Create and activate an environment (example)
   ```bash
   conda env create -f environment.yml
   conda activate vl-realtime
   ```
2. Install the CUDA-enabled PyTorch stack (adjust the wheel index if you need a different CUDA version)
   ```bash
   python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu124 \
       torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
   ```
3. Install the project Python dependencies
   ```bash
   python -m pip install -r requirements.txt
   ```
4. Download YOLOE weights if you have not already (see Ultralytics docs) and place them where `config/models.yaml` expects (`yoloe-11s-seg-pf.pt` by default).

The first launch will also download SmolVLM2 from Hugging Face for local inference. SmolVLM2 requires `num2words`; this is now part of `requirements.txt`, so make sure you run the install step inside the same environment you use to execute the app.

**Verify Ultralytics:** YOLOE ships with Ultralytics 8.3.0+. After installing the requirements, confirm the class is available from the same interpreter you will run the app with:
```bash
python -c "from importlib import import_module; module = import_module('ultralytics'); print('YOLOE available' if getattr(module, 'YOLOE', None) else 'YOLOE missing')"
```
If the command reports "YOLOE missing", upgrade Ultralytics in that environment with `python -m pip install --upgrade ultralytics`.

## Running

### Desktop loop
```bash
python -m src.app
```
Keyboard controls (from `config/default.yaml`):
- `c` : open chat prompt in the terminal
- `p` : toggle prompt-free tracking
- `m` : toggle mask overlay
- `ESC` : exit

### FastAPI server + browser UI
```bash
python -m src.server.api
# open http://localhost:8000
```
Browser UI highlights:
- Header button toggles prompt-free tracking.
- Chat panel streams SmolVLM2 answers and controller acknowledgements.
- Status line summarizes current detector and tracker state.

## Interaction Model

- **Detect objects** by asking: "Detect the bicycles" → YOLOE switches to text-prompt detection.
- **Track objects**: "Track the yellow mug" enables segmentation masks for that class.
- **Stop**: "Stop tracking" or "Stop detection".
- **Prompt-free**: "Enable prompt-free detection" (or use the button) tracks everything YOLOE sees.
- Ask open-ended questions ("What is happening on the desk?") and SmolVLM2 will answer using a short stack of recent frames, so temporal phrasing like "What just happened?" works out of the box.

## Configuration

### `config/models.yaml`
```yaml
detector:
  backend: "yolo_e"
  yolo_e:
    weights: "yoloe-11s-seg-pf.pt"
    prompt_free_default: false
    tracking_default: []

vqa:
  backend: "smolvlm2"
  smolvlm2:
    model_name: "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
```

### `config/default.yaml`
Key fields:
- `source` / `webcam_index`
- `visualize.show_masks`, `mask_color`, `mask_alpha`
- `performance.detector_period_ms`
- Hotkeys under `controls`
- VLM context (`vlm.context_frames`, `vlm.context_stride`) controlling how many buffered frames feed the vision-language model

Modify these files (or provide custom copies) to adjust defaults. Both the CLI and server read them on startup.

## Performance Tips

- Use the smaller YOLOE checkpoints for faster FPS if needed.
- Increase `performance.detector_period_ms` to run the detector less frequently on low-end GPUs.
- Disable mask overlay (`visualize.show_masks: false`) to reduce compositing overhead.
- SmolVLM2 runs locally; lower `max_new_tokens` or temperature in `config/models.yaml` if responses are too verbose or slow.
- The VLM inference runs on a background worker so the video loop stays responsive while answers are generated.

## Troubleshooting

- **Webcam unavailable**: update `webcam_index` or confirm the device is free.
- **CUDA errors**: ensure the installed torch wheel matches your driver (see setup step 2).
- **Slow UI**: toggle prompt-free off when you only need on-demand detection via chat.
- **Model downloads too slow**: set `HF_HOME` to a persistent cache location before first launch.
- **Class import mismatch (YOLOE missing)**: run the Ultralytics check command above in the same shell you use for the app; reinstall Ultralytics if necessary.
- **SmolVLM2 processor errors about `num2words`**: reinstall project requirements inside the active environment (`python -m pip install -r requirements.txt`).
- **Intent parser fallback message**: The console may print `[intent] zero-shot classifier unavailable...`; this just means offline keyword parsing is in use and can be ignored unless you want HF zero-shot support.

## License

MIT
