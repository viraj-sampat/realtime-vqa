import argparse
import time
import threading
import cv2, yaml, uvicorn
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Tuple
from src.pipeline import build_detector, build_captioner, build_vqa, apply_overrides
from src.visualize import draw_box_label, overlay_mask, put_caption
from src.segment.sam2 import SAM2Segmenter


def _parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--models", default="config/models.yaml")
    parser.add_argument("--detector-backend", choices=["yolo_v8", "qwen_vl"], help="Override detector backend")
    parser.add_argument("--captioner-backend", choices=["blip"], help="Override captioner backend")
    parser.add_argument("--vqa-backend", choices=["blip_vqa", "qwenvl"], help="Override VQA backend")
    parser.add_argument("--segmenter-backend", choices=["sam2", "sam_v1", "none"], help="Override segmenter backend or disable")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[server] ignoring unknown args: {unknown}")
    return args


app = FastAPI()
_args = _parse_cli_args()
_cfg = yaml.safe_load(open(_args.config))
_models = yaml.safe_load(open(_args.models))
_overrides = {}
if getattr(_args, 'detector_backend', None):
    _overrides['detector'] = _args.detector_backend
if getattr(_args, 'captioner_backend', None):
    _overrides['captioner'] = _args.captioner_backend
if getattr(_args, 'vqa_backend', None):
    _overrides['vqa'] = _args.vqa_backend
if getattr(_args, 'segmenter_backend', None):
    _overrides['segmenter'] = _args.segmenter_backend
apply_overrides(_cfg, _models, _overrides if _overrides else None)

_detector = build_detector({"detector": _models["detector"], **_cfg})
_captioner = build_captioner({"captioner": _models["captioner"]})
_vqa = build_vqa({"vqa": _models["vqa"]})

print(f"[detector] backend active: {_models['detector']['backend']}")
print(f"[chat] backend active: {_models['vqa']['backend']}")

# Segmenter
_seg_cfg = _models.get("segmenter", {})
_seg_backend = _seg_cfg.get("backend", "sam2")
_segmenter = None
if _seg_backend:
    _seg_params = _seg_cfg.get(_seg_backend, {})
    try:
        _segmenter = SAM2Segmenter(backend=_seg_backend, **_seg_params)
    except Exception as e:
        print(f"[segmenter] failed to init '{_seg_backend}': {e}")
        # Try fallback to SAM v1 if configured
        try:
            _segmenter = SAM2Segmenter(backend="sam_v1", **_seg_cfg.get("sam_v1", {}))
            print("[segmenter] fallback to sam_v1 initialized")
        except Exception as e2:
            print(f"[segmenter] sam_v1 fallback failed: {e2}")
            _segmenter = None
else:
    print("[segmenter] backend disabled")
print(f"[segmenter] backend active: {('none' if _segmenter is None else _segmenter.backend)}")

# Performance tuning
_perf = _cfg.get("performance", {})
_det_period = max(0.05, float(_perf.get("detector_period_ms", 200)) / 1000.0)
_seg_period = max(0.05, float(_perf.get("segmenter_period_ms", 500)) / 1000.0)
_stream_max_side = int(_perf.get("stream_max_side", 960))

# Shared inference state
_last_dets = []
_last_masks = []
_state_lock = threading.Lock()


def _build_segmentation_context(dets, masks, frame_shape):
    if not dets or not masks:
        return ""
    H, W = frame_shape[:2]
    total_pixels = float(max(1, H * W))
    parts = []
    for det, mask in zip(dets, masks):
        if mask is None:
            continue
        try:
            count = float(np.count_nonzero(mask))
        except Exception:
            continue
        if count <= 0:
            continue
        frac = max(0.0, min(100.0, (count / total_pixels) * 100.0))
        box = det.get("box", [0, 0, 0, 0])
        label = det.get("label", "object")
        try:
            bx = [int(round(v)) for v in box]
        except Exception:
            bx = [0, 0, 0, 0]
        parts.append(f"{label} (~{frac:.1f}% area) near box {bx}")
    if not parts:
        return ""
    return "Segmentation summary: " + "; ".join(parts) + "."


class _Camera:
    def __init__(self, source: str, webcam_index: int = 0):
        if source == "webcam":
            self.cap = cv2.VideoCapture(webcam_index)
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest = frame
            # Throttle if video source is too fast
            time.sleep(0.001)

    def get_latest(self):
        with self.lock:
            if self.latest is None:
                return None
            return self.latest.copy()

    def release(self):
        self.running = False
        try:
            self.t.join(timeout=0.5)
        except Exception:
            pass
        self.cap.release()


_cam = _Camera(_cfg.get("source", "webcam"), _cfg.get("webcam_index", 0))


def _infer_loop():
    next_det = 0.0
    next_seg = 0.0
    while True:
        frame = _cam.get_latest()
        if frame is None:
            time.sleep(0.01)
            continue
        now = time.time()
        if now >= next_det:
            try:
                dets = _detector(frame)
            except Exception:
                dets = []
            with _state_lock:
                global _last_dets
                _last_dets = dets
            next_det = now + _det_period
        if now >= next_seg and _ui_state.get("show_masks", False) and _segmenter is not None:
            with _state_lock:
                dets_snapshot = list(_last_dets)
            try:
                boxes = [d["box"] for d in dets_snapshot]
                masks = _segmenter.masks_from_boxes(frame, boxes) if boxes else []
            except Exception as e:
                print(f"[segmenter] mask computation failed: {e}")
                masks = []
            with _state_lock:
                global _last_masks
                _last_masks = masks
            next_seg = now + _seg_period
        time.sleep(0.005)


# Start background inference
threading.Thread(target=_infer_loop, daemon=True).start()


@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    dets = _detector(img)
    scene = _captioner.caption_from_bgr(img, max_new_tokens=_cfg["caption"]["max_new_tokens"])
    return {"scene_caption": scene, "detections": dets}


def _mjpeg_stream():
    while True:
        frame = _cam.get_latest()
        if frame is None:
            time.sleep(0.01)
            continue
        canvas = frame.copy()
        with _state_lock:
            dets = list(_last_dets)
            masks = list(_last_masks)
        for d in dets:
            canvas = draw_box_label(canvas, d["box"], d["label"], d["score"])
        if _ui_state.get("show_masks", False) and masks:
            # Overlay masks with user-selected color/alpha
            col = _ui_state.get("mask_color", (0, 255, 0))
            alpha = float(_ui_state.get("mask_alpha", 0.35))
            for m in masks:
                canvas = overlay_mask(canvas, m, color=col, alpha=alpha)
        # Status banner with detection/mask counts and segmenter state
        try:
            if not _ui_state.get("show_masks", False):
                masks_info = "off"
            elif _segmenter is None:
                masks_info = "no-seg"
            else:
                masks_info = str(len(masks))
            banner = f"Detections: {len(dets)}  |  Masks: {masks_info}"
            canvas = put_caption(canvas, banner, org=(10, 24))
        except Exception:
            pass
        # Downscale stream for bandwidth if configured
        if _stream_max_side and max(canvas.shape[0], canvas.shape[1]) > _stream_max_side:
            H, W = canvas.shape[:2]
            scale = _stream_max_side / float(max(H, W))
            nw, nh = int(round(W * scale)), int(round(H * scale))
            canvas = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', canvas)
        if not ok:
            continue
        jpg = buf.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        time.sleep(0.03)  # ~30-33 FPS cap


@app.get("/video")
def video():
    return StreamingResponse(_mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame")


class ChatRequest(BaseModel):
    question: str
    max_new_tokens: int | None = 128
    temperature: float | None = 0.8
    top_p: float | None = 0.9
    top_k: int | None = 50
    repetition_penalty: float | None = 1.1
    do_sample: bool | None = True


@app.post("/chat")
async def chat(req: ChatRequest):
    frame = _cam.get_latest()
    if frame is None:
        return {"answer": "No frame available yet. Please try again in a moment."}
    with _state_lock:
        dets_snapshot = list(_last_dets)
        masks_snapshot = list(_last_masks)
    seg_context = _build_segmentation_context(dets_snapshot, masks_snapshot, frame.shape)
    question = req.question
    if seg_context:
        question = f"{seg_context}\nUse this context to answer the question: {req.question}"

    ans = _vqa.answer_from_bgr(
        frame,
        question,
        max_new_tokens=req.max_new_tokens or 128,
        temperature=req.temperature if req.temperature is not None else 0.8,
        top_p=req.top_p if req.top_p is not None else 0.9,
        top_k=req.top_k if req.top_k is not None else 50,
        repetition_penalty=req.repetition_penalty if req.repetition_penalty is not None else 1.1,
        do_sample=req.do_sample if req.do_sample is not None else True,
    )
    return {"answer": ans}


class SettingsRequest(BaseModel):
    show_masks: Optional[bool] = None
    mask_color: Optional[str] = None  # hex like #RRGGBB
    mask_alpha: Optional[float] = None  # 0..1


def _bgr_to_hex(color: Tuple[int, int, int]) -> str:
    b, g, r = color
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_bgr(s: str) -> Tuple[int, int, int]:
    s = s.strip()
    if s.startswith('#'):
        s = s[1:]
    if len(s) != 6:
        raise ValueError("Expected hex color like #RRGGBB")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return (b, g, r)


# UI-adjustable state for overlays
_ui_state = {
    "show_masks": bool(_cfg.get("visualize", {}).get("show_masks", False)),
    "mask_color": (0, 255, 0),  # BGR
    "mask_alpha": 0.35,
}


@app.get("/settings")
def get_settings():
    return {
        "show_masks": _ui_state["show_masks"],
        "mask_color": _bgr_to_hex(_ui_state["mask_color"]),
        "mask_alpha": _ui_state["mask_alpha"],
    }


@app.post("/settings")
def set_settings(req: SettingsRequest):
    if req.show_masks is not None:
        _ui_state["show_masks"] = bool(req.show_masks)
    if req.mask_color is not None:
        try:
            _ui_state["mask_color"] = _hex_to_bgr(req.mask_color)
        except Exception:
            pass
    if req.mask_alpha is not None:
        try:
            _ui_state["mask_alpha"] = float(max(0.0, min(1.0, req.mask_alpha)))
        except Exception:
            pass
    return get_settings()


app.mount("/", StaticFiles(directory="src/server/web", html=True), name="web")


@app.on_event("shutdown")
def _shutdown():
    try:
        _cam.release()
    except Exception:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host=_cfg["server"]["host"], port=_cfg["server"]["port"])
