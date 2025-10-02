import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from src.capture import open_source, read_frame
from src.detector.yolo_e import YOLOEDetector, YOLOEController
from src.utils import FPSTracker
from src.visualize import draw_box_label, overlay_mask, put_caption, put_fps
from src.caption.smolvlm2 import SmolVLM2VQA


def _hex_to_bgr(value: str) -> Tuple[int, int, int]:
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


def _build_segmentation_context(detections: Sequence[Dict[str, Any]], frame_shape: Sequence[int]) -> str:
    if not detections or len(frame_shape) < 2:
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


def _log_controls(prompt_free_key: str, mask_key: str, chat_key: str) -> None:
    controls = [
        f"ESC=quit",
        f"{chat_key}=chat",
        f"{prompt_free_key}=toggle prompt-free",
        f"{mask_key}=toggle masks",
    ]
    print(f"[controls] {' | '.join(controls)}")


def run_realtime(cfg_path: str = "config/default.yaml", models_path: str = "config/models.yaml") -> None:
    cfg = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))
    models = yaml.safe_load(open(models_path, "r", encoding="utf-8"))

    source = cfg.get("source", "webcam")
    webcam_index = int(cfg.get("webcam_index", 0))
    max_det = int(cfg.get("max_det", 50))

    visualize_cfg = cfg.get("visualize", {})
    show_boxes = bool(visualize_cfg.get("show_boxes", True))
    show_masks = bool(visualize_cfg.get("show_masks", False))
    show_fps = bool(visualize_cfg.get("show_fps", True))
    mask_color = _hex_to_bgr(visualize_cfg.get("mask_color", "#00ff00"))
    mask_alpha = float(visualize_cfg.get("mask_alpha", 0.35))
    chat_overlay_seconds = float(visualize_cfg.get("chat_overlay_seconds", 10.0))

    perf_cfg = cfg.get("performance", {})
    det_period = max(0.05, float(perf_cfg.get("detector_period_ms", 200)) / 1000.0)
    vlm_cfg = cfg.get("vlm", {})
    vlm_context = max(1, int(vlm_cfg.get("context_frames", 6)))
    vlm_stride = max(1, int(vlm_cfg.get("context_stride", 1)))
    vlm_buffer = deque(maxlen=vlm_context * max(3, vlm_stride))

    controls_cfg = cfg.get("controls", {})
    prompt_free_key = controls_cfg.get("prompt_free_hotkey", "p")
    mask_key = controls_cfg.get("mask_hotkey", "m")
    chat_key = controls_cfg.get("chat_hotkey", "c")

    det_cfg = models.get("detector", {}).get("yolo_e", {})
    detector = YOLOEDetector(
        weights=det_cfg.get("weights", "yoloe-11s-seg-pf.pt"),
        device=det_cfg.get("device", "auto"),
        imgsz=det_cfg.get("imgsz", cfg.get("img_size", 640)),
        conf=det_cfg.get("conf", cfg.get("conf_thresh", 0.25)),
        iou=det_cfg.get("iou", cfg.get("iou_thresh", 0.45)),
    )
    controller = YOLOEController(detector)

    defaults_ack: List[str] = []
    if det_cfg.get("prompt_free_default"):
        defaults_ack.append(controller.set_prompt_free(True))
    tracking_default = det_cfg.get("tracking_default") or []
    if tracking_default:
        defaults_ack.extend(controller.begin_tracking(tracking_default))

    vqa_cfg = models.get("vqa", {}).get("smolvlm2", {})
    vqa = SmolVLM2VQA(
        model_name=vqa_cfg.get("model_name", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
        device=vqa_cfg.get("device", "auto"),
    )
    vqa_params = dict(
        max_new_tokens=int(vqa_cfg.get("max_new_tokens", 128)),
        temperature=float(vqa_cfg.get("temperature", 0.8)),
        top_p=float(vqa_cfg.get("top_p", 0.9)),
        top_k=int(vqa_cfg.get("top_k", 50)),
        repetition_penalty=float(vqa_cfg.get("repetition_penalty", 1.05)),
        do_sample=bool(vqa_cfg.get("do_sample", True)),
    )

    vqa_executor = ThreadPoolExecutor(max_workers=1) if vqa is not None else None
    pending_vqa: Optional[Dict[str, Any]] = None
    cap = open_source(source, webcam_index)
    print("[source] streaming from", source if source != "webcam" else f"webcam index {webcam_index}")
    print("[detector] YOLOE backend ready")
    print("[chat] SmolVLM2 VQA ready")
    if defaults_ack:
        for ack in defaults_ack:
            print(f"[init] {ack}")
    _log_controls(prompt_free_key, mask_key, chat_key)

    frame_index = 0
    fps = FPSTracker()
    dets: List[Dict[str, Any]] = []
    masks: List[np.ndarray] = []
    seg_summary = ""
    chat_overlay: Optional[str] = None
    chat_overlay_expiry: float = 0.0
    last_det_ts = 0.0

    prompt_free_key_code = ord(prompt_free_key.lower())
    mask_key_code = ord(mask_key.lower())
    chat_key_code = ord(chat_key.lower())

    while True:
        frame = read_frame(cap)
        if frame is None:
            break
        if frame_index % vlm_stride == 0:
            vlm_buffer.append(frame.copy())
        fps.tick()
        now = time.time()

        if pending_vqa is not None and pending_vqa["future"].done():
            future = pending_vqa["future"]
            question_text = pending_vqa["question"]
            control_ack = pending_vqa["control_ack"]
            try:
                answer = future.result()
                fragments = [f"Q: {question_text}", f"A: {answer}"]
                if control_ack:
                    ack_text = " | ".join(control_ack)
                    print(f"[control] {ack_text}")
                    fragments.append(ack_text)
                chat_overlay = " | ".join(fragments)
                chat_overlay_expiry = time.time() + chat_overlay_seconds
                print(f"[chat] {answer}")
            except Exception as exc:
                error_text = f"[chat] VQA failed: {exc}"
                print(error_text)
                chat_overlay = error_text
                chat_overlay_expiry = time.time() + chat_overlay_seconds
            pending_vqa = None

        if now - last_det_ts >= det_period:
            dets = controller(frame)
            last_det_ts = now
            state_snapshot = controller.get_state_snapshot()
            if state_snapshot.segment_enabled:
                show_masks = True
            masks = []
            for det in dets:
                mask = det.get("mask")
                if mask is None:
                    continue
                masks.append(np.asarray(mask, dtype=bool))
            seg_summary = controller.get_segmentation_summary()
            if not state_snapshot.segment_enabled:
                masks = []
        else:
            state_snapshot = controller.get_state_snapshot()
            if not state_snapshot.segment_enabled:
                masks = []

        canvas = frame.copy()
        if show_masks and masks:
            for mask in masks:
                canvas = overlay_mask(canvas, mask, color=mask_color, alpha=mask_alpha)

        if show_boxes and dets:
            for det in dets[:max_det]:
                canvas = draw_box_label(canvas, det.get("box"), det.get("label"), det.get("score"))

        banner = f"Detections: {len(dets)}"
        status_text = controller.status_text()
        if status_text:
            banner += f"  |  {status_text}"
        canvas = put_caption(canvas, banner, org=(10, 24))

        if seg_summary:
            canvas = put_caption(canvas, seg_summary, org=(10, 52))

        if chat_overlay and now < chat_overlay_expiry:
            canvas = put_caption(canvas, chat_overlay, org=(10, canvas.shape[0] - 24))
        elif chat_overlay and now >= chat_overlay_expiry:
            chat_overlay = None

        frame_index += 1
        fps.tock()
        if show_fps:
            canvas = put_fps(canvas, fps.fps)

        cv2.imshow("VL Realtime (YOLOE + SmolVLM2)", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == mask_key_code:
            show_masks = not show_masks
            if not show_masks:
                masks = []
            state = "on" if show_masks else "off"
            print(f"[masks] overlay {state}")
        elif key == prompt_free_key_code:
            message = controller.toggle_prompt_free()
            print(f"[control] {message}")
            chat_overlay = message
            chat_overlay_expiry = now + chat_overlay_seconds
        elif key == chat_key_code:
            try:
                question_text = input("\n[chat] Ask about the scene (empty to cancel): ").strip()
            except EOFError:
                question_text = ""
            if question_text:
                control_ack = controller.handle_chat_command(question_text)
                seg_context = _build_segmentation_context(dets, frame.shape)
                prompt = question_text
                if seg_context:
                    prompt = f"{seg_context}\nUse this context to answer the question: {question_text}"
                if vqa is None or vqa_executor is None:
                    print('[chat] VQA backend unavailable.')
                    continue
                if pending_vqa is not None:
                    print('[chat] Another question is already being processed. Please wait.')
                    continue
                frames_for_vqa = list(vlm_buffer)[-vlm_context:]
                if not frames_for_vqa:
                    frames_for_vqa = [frame.copy()]
                else:
                    frames_for_vqa = [f.copy() for f in frames_for_vqa]
                future = vqa_executor.submit(lambda: vqa.answer_from_frames(frames_for_vqa, prompt, **vqa_params))
                pending_vqa = {"future": future, "question": question_text, "control_ack": control_ack or []}
                chat_overlay = f"Q: {question_text} | Processing..."
                chat_overlay_expiry = now + chat_overlay_seconds
                continue

    cap.release()
    cv2.destroyAllWindows()
    if vqa_executor is not None:
        vqa_executor.shutdown(wait=False)
