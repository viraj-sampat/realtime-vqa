import argparse
import asyncio
import threading
from collections import deque
import time
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
import uvicorn
import yaml
import json
from functools import partial
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.detector.yolo_e import YOLOEDetector, YOLOEController
from src.caption.smolvlm2 import SmolVLM2VQA, _trim_to_sentence
from src.visualize import draw_box_label, overlay_mask, put_caption


def _parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--models", default="config/models.yaml")
    return parser.parse_args()


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    s = (value or "").strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) != 6:
        return (0, 255, 0)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
    except ValueError:
        return (0, 255, 0)
    return (b, g, r)


def _build_segmentation_context(detections: List[Dict[str, Any]], frame_shape: Sequence[int]) -> str:
    if not detections:
        return ""
    height, width = frame_shape[:2]
    total_pixels = float(max(1, height * width))
    parts: List[str] = []
    for det in detections:
        mask = det.get("mask")
        if mask is None:
            continue
        mask_arr = np.asarray(mask, dtype=bool)
        count = float(np.count_nonzero(mask_arr))
        if count <= 0:
            continue
        share = max(0.0, min(100.0, (count / total_pixels) * 100.0))
        box = det.get("box", [0, 0, 0, 0])
        try:
            box_disp = [int(round(v)) for v in box]
        except Exception:
            box_disp = [0, 0, 0, 0]
        label = det.get("label", "object")
        parts.append(f"{label} (~{share:.1f}% area) near box {box_disp}")
        if len(parts) >= 5:
            break
    if not parts:
        return ""
    return "Segmentation summary: " + "; ".join(parts) + "."


class _Camera:
    def __init__(self, source: str, webcam_index: int = 0, buffer_size: int = 18, buffer_stride: int = 1):
        if source == "webcam":
            self.cap = cv2.VideoCapture(webcam_index)
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        self.lock = threading.Lock()
        self.latest = None
        self.buffer = deque(maxlen=max(1, buffer_size))
        self.buffer_stride = max(1, buffer_stride)
        self._frame_mod = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest = frame.copy()
                self._frame_mod += 1
                if self._frame_mod % self.buffer_stride == 0:
                    self.buffer.append(self.latest.copy())
            time.sleep(0.001)

    def get_latest(self):
        with self.lock:
            if self.latest is None:
                return None
            return self.latest.copy()

    def get_last_frames(self, count: int, stride: int = 1) -> List[np.ndarray]:
        with self.lock:
            frames = list(self.buffer)
            latest = None if self.latest is None else self.latest.copy()
        if not frames and latest is not None:
            frames = [latest]
        if frames:
            stride = max(1, stride)
            if stride > 1:
                frames = frames[-count * stride :: stride] if count else frames[::stride]
            else:
                frames = frames[-count:] if count else frames
        if latest is not None:
            if not frames or not np.array_equal(frames[-1], latest):
                frames.append(latest)
        if count:
            frames = frames[-count:]
        return [frame.copy() for frame in frames]

    def release(self):
        self.running = False
        try:
            self.thread.join(timeout=0.5)
        except Exception:
            pass
        self.cap.release()


class ChatRequest(BaseModel):
    question: str
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    do_sample: bool | None = None


class PromptFreeRequest(BaseModel):
    enabled: bool


app = FastAPI()
_args = _parse_cli_args()
_cfg = yaml.safe_load(open(_args.config, "r", encoding="utf-8"))
_models = yaml.safe_load(open(_args.models, "r", encoding="utf-8"))

_vlm_cfg = _cfg.get("vlm", {})
_vlm_context = max(1, int(_vlm_cfg.get("context_frames", 6)))
_vlm_stride = max(1, int(_vlm_cfg.get("context_stride", 1)))
_buffer_size = _vlm_context * max(3, _vlm_stride)

_visualize = _cfg.get("visualize", {})
_show_boxes = bool(_visualize.get("show_boxes", True))
_show_masks = bool(_visualize.get("show_masks", False))
_mask_color = _hex_to_bgr(_visualize.get("mask_color", "#00ff00"))
_mask_alpha = float(_visualize.get("mask_alpha", 0.35))
_stream_max_side = int(_cfg.get("performance", {}).get("stream_max_side", 960))
_det_period = max(0.05, float(_cfg.get("performance", {}).get("detector_period_ms", 200)) / 1000.0)
_max_det = int(_cfg.get("max_det", 50))

_det_cfg = _models.get("detector", {}).get("yolo_e", {})
_detector = YOLOEDetector(
    weights=_det_cfg.get("weights", "yoloe-11s-seg-pf.pt"),
    device=_det_cfg.get("device", "auto"),
    imgsz=_det_cfg.get("imgsz", _cfg.get("img_size", 640)),
    conf=_det_cfg.get("conf", _cfg.get("conf_thresh", 0.25)),
    iou=_det_cfg.get("iou", _cfg.get("iou_thresh", 0.45)),
)
_controller = YOLOEController(_detector)

_defaults_ack: List[str] = []
if _det_cfg.get("prompt_free_default"):
    _defaults_ack.append(_controller.set_prompt_free(True))
_tracking_default = _det_cfg.get("tracking_default") or []
if _tracking_default:
    _defaults_ack.extend(_controller.begin_tracking(_tracking_default))

_vqa_cfg = _models.get("vqa", {}).get("smolvlm2", {})
_vqa = SmolVLM2VQA(
    model_name=_vqa_cfg.get("model_name", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
    device=_vqa_cfg.get("device", "auto"),
)
_vqa_params = dict(
    max_new_tokens=int(_vqa_cfg.get("max_new_tokens", 128)),
    temperature=float(_vqa_cfg.get("temperature", 0.8)),
    top_p=float(_vqa_cfg.get("top_p", 0.9)),
    top_k=int(_vqa_cfg.get("top_k", 50)),
    repetition_penalty=float(_vqa_cfg.get("repetition_penalty", 1.05)),
    do_sample=bool(_vqa_cfg.get("do_sample", True)),
)

_cam = _Camera(
    _cfg.get("source", "webcam"),
    _cfg.get("webcam_index", 0),
    buffer_size=_buffer_size,
    buffer_stride=_vlm_stride,
)
_printed_init = False

_state_lock = threading.Lock()
_last_dets: List[Dict[str, Any]] = []
_last_seg_summary: str = ""


@app.on_event("startup")
async def _on_startup():
    global _printed_init
    if not _printed_init:
        print("[source] streaming from", _cfg.get("source", "webcam"))
        print("[detector] YOLOE controller ready")
        print("[chat] SmolVLM2 VQA ready")
        for ack in _defaults_ack:
            print(f"[init] {ack}")
        _printed_init = True


def _mjpeg_stream():
    last_det_ts = 0.0
    while True:
        frame = _cam.get_latest()
        if frame is None:
            time.sleep(0.01)
            continue
        now = time.time()
        if now - last_det_ts >= _det_period:
            dets = _controller(frame)
            seg_summary = _controller.get_segmentation_summary()
            with _state_lock:
                global _last_dets, _last_seg_summary
                _last_dets = dets
                _last_seg_summary = seg_summary
            last_det_ts = now
        else:
            with _state_lock:
                dets = list(_last_dets)
                seg_summary = _last_seg_summary

        canvas = frame.copy()
        if _show_masks:
            for det in dets:
                mask = det.get("mask")
                if mask is None:
                    continue
                canvas = overlay_mask(canvas, np.asarray(mask, dtype=bool), color=_mask_color, alpha=_mask_alpha)
        if _show_boxes:
            for det in dets[:_max_det]:
                canvas = draw_box_label(canvas, det.get("box"), det.get("label"), det.get("score"))

        banner = f"Detections: {len(dets)}"
        status = _controller.status_text()
        if status:
            banner += f"  |  {status}"
        canvas = put_caption(canvas, banner, org=(10, 24))
        if seg_summary:
            canvas = put_caption(canvas, seg_summary, org=(10, 52))

        if _stream_max_side and max(canvas.shape[0], canvas.shape[1]) > _stream_max_side:
            h, w = canvas.shape[:2]
            scale = _stream_max_side / float(max(h, w))
            nw, nh = int(round(w * scale)), int(round(h * scale))
            canvas = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", canvas)
        if not ok:
            continue
        jpg = buf.tobytes()
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        time.sleep(0.03)


@app.get("/video")
def video():
    return StreamingResponse(_mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/detector/state")
def detector_state():
    state = _controller.get_state_snapshot()
    with _state_lock:
        det_count = len(_last_dets)
        seg_summary = _last_seg_summary
    return {
        "prompt_free": state.prompt_free,
        "detecting": state.detect_classes,
        "tracking": state.segment_classes if state.segment_enabled else [],
        "segment_enabled": state.segment_enabled,
        "status": _controller.status_text(),
        "detections": det_count,
        "segmentation_summary": seg_summary,
    }


@app.post("/detector/prompt_free")
def set_prompt_free(req: PromptFreeRequest):
    try:
        message = _controller.set_prompt_free(bool(req.enabled))
        return {"message": message, "status": _controller.status_text()}
    except Exception as exc:
        print(f"[error] prompt-free update failed: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to update prompt-free state: {exc}", "status": _controller.status_text()},
        )


@app.post("/detector/prompt_free/toggle")
def toggle_prompt_free():
    try:
        message = _controller.toggle_prompt_free()
        return {"message": message, "status": _controller.status_text()}
    except Exception as exc:
        print(f"[error] prompt-free toggle failed: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to toggle prompt-free state: {exc}", "status": _controller.status_text()},
        )


@app.post("/chat")
async def chat(req: ChatRequest, stream: bool = False):
    question = (req.question or "").strip()
    if not question:
        return {"answer": "", "ack": [], "status": _controller.status_text()}
    frame = _cam.get_latest()
    if frame is None:
        return {"answer": "No frame available yet. Please try again in a moment.", "ack": [], "status": _controller.status_text()}

    try:
        control_ack = _controller.handle_chat_command(question)
    except Exception as exc:
        print(f"[chat] controller handling failed: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Controller handling failed: {exc}", "ack": [], "status": _controller.status_text()},
        )

    with _state_lock:
        dets_snapshot = list(_last_dets)
    seg_context = _build_segmentation_context(dets_snapshot, frame.shape)
    prompt = question
    if seg_context:
        prompt = f"{seg_context}\nUse this context to answer the question: {question}"

    params = dict(_vqa_params)
    if req.max_new_tokens is not None:
        params["max_new_tokens"] = int(req.max_new_tokens)
    if req.temperature is not None:
        params["temperature"] = float(req.temperature)
    if req.top_p is not None:
        params["top_p"] = float(req.top_p)
    if req.top_k is not None:
        params["top_k"] = int(req.top_k)
    if req.repetition_penalty is not None:
        params["repetition_penalty"] = float(req.repetition_penalty)
    if req.do_sample is not None:
        params["do_sample"] = bool(req.do_sample)

    frames_for_vqa = _cam.get_last_frames(_vlm_context, _vlm_stride)
    if not frames_for_vqa:
        frames_for_vqa = [frame.copy()]
    else:
        frames_for_vqa = [f.copy() for f in frames_for_vqa]

    if stream:
        async def event_generator():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def producer():
                try:
                    for delta in _vqa.stream_answer_from_frames(frames_for_vqa, prompt, **params):
                        asyncio.run_coroutine_threadsafe(queue.put({"delta": delta}), loop)
                except Exception as exc:  # propagate error
                    asyncio.run_coroutine_threadsafe(queue.put({"error": str(exc)}), loop)
                finally:
                    asyncio.run_coroutine_threadsafe(queue.put({"done": True}), loop)

            threading.Thread(target=producer, daemon=True).start()
            answer_parts: List[str] = []
            while True:
                item = await queue.get()
                if "delta" in item:
                    token = item["delta"]
                    if token:
                        answer_parts.append(token)
                        yield f"data: {json.dumps({'delta': token})}\n\n"
                elif "error" in item:
                    payload = {
                        "error": f"VQA inference failed: {item['error']}",
                        "ack": control_ack,
                        "status": _controller.status_text(),
                        "done": True,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    break
                elif item.get("done"):
                    answer_text = _trim_to_sentence("".join(answer_parts))
                    payload = {
                        "answer": answer_text,
                        "ack": control_ack,
                        "status": _controller.status_text(),
                        "done": True,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    break

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    try:
        loop = asyncio.get_running_loop()
        answer = await loop.run_in_executor(
            None,
            lambda: _vqa.answer_from_frames(frames_for_vqa, prompt, **params),
        )
    except Exception as exc:
        print(f"[chat] VQA inference failed: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": f"VQA inference failed: {exc}", "ack": control_ack, "status": _controller.status_text()},
        )
    return {"answer": answer, "ack": control_ack, "status": _controller.status_text()}



app.mount("/", StaticFiles(directory="src/server/web", html=True), name="web")


@app.on_event("shutdown")
def _shutdown():
    try:
        _cam.release()
    except Exception:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host=_cfg.get("server", {}).get("host", "0.0.0.0"), port=_cfg.get("server", {}).get("port", 8000))
