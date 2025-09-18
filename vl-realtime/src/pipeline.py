import yaml, cv2, time
import numpy as np
from src.utils import FPSTracker, get_device
from src.capture import open_source, read_frame
from src.visualize import draw_box_label, put_caption, put_fps, overlay_mask
from src.detector.yolo_v8 import YOLOv8Detector
from src.detector.qwen_vl import QwenVLBBoxDetector
from src.detector.yolo_e import YOLOEDetector, YOLOEController
from src.segment.sam2 import SAM2Segmenter
from src.caption.blip import BLIPCaptioner
from src.caption.blip_vqa import BLIPVQA
from src.caption.qwenvl import QwenVL
from src.caption.smolvlm2 import SmolVLM2VQA


def apply_overrides(cfg, mc, overrides):
    if not overrides:
        return
    det_backend = overrides.get("detector") if overrides else None
    if det_backend:
        if det_backend not in mc["detector"]:
            raise ValueError(f"Detector backend '{det_backend}' not configured")
        mc["detector"]["backend"] = det_backend
    cap_backend = overrides.get("captioner") if overrides else None
    if cap_backend:
        if cap_backend not in mc["captioner"]:
            raise ValueError(f"Captioner backend '{cap_backend}' not configured")
        mc["captioner"]["backend"] = cap_backend
    vqa_backend = overrides.get("vqa") if overrides else None
    if vqa_backend:
        if vqa_backend not in mc["vqa"]:
            raise ValueError(f"VQA backend '{vqa_backend}' not configured")
        mc["vqa"]["backend"] = vqa_backend
    seg_backend = overrides.get("segmenter") if overrides else None
    if seg_backend is not None:
        mc.setdefault("segmenter", {})
        if seg_backend in ("none", "disabled", "off"):
            mc["segmenter"]["backend"] = None
            cfg.setdefault("visualize", {})["show_masks"] = False
        else:
            if seg_backend not in mc["segmenter"]:
                raise ValueError(f"Segmenter backend '{seg_backend}' not configured")
            mc["segmenter"]["backend"] = seg_backend
            if "visualize" in cfg:
                cfg["visualize"]["show_masks"] = bool(cfg["visualize"].get("show_masks", True))


def build_detector(cfg):
    det_cfg = cfg["detector"]
    backend = det_cfg.get("backend", "yolo_v8")
    if backend == "yolo_v8":
        m = det_cfg["yolo_v8"]
        return YOLOv8Detector(weights=m["weights"], conf=cfg["conf_thresh"], iou=cfg["iou_thresh"], imgsz=m.get("imgsz", 640))
    elif backend == "qwen_vl":
        m = det_cfg["qwen_vl"]
        return QwenVLBBoxDetector(
            model_name=m["model_name"],
            device=m["device"],
            fp16=m["fp16"],
            max_objects=m.get("max_objects", 8),
            resize_shorter=m.get("resize_shorter", 768),
            max_new_tokens=m.get("max_new_tokens", 128),
            temperature=m.get("temperature", 0.2),
            top_p=m.get("top_p", 0.8),
            top_k=m.get("top_k", 40),
            repetition_penalty=m.get("repetition_penalty", 1.05),
            do_sample=m.get("do_sample", True),
        )
    elif backend == "yolo_e":
        m = det_cfg["yolo_e"]
        detector = YOLOEDetector(
            weights=m.get("weights", "yoloe-11s-seg-pf.pt"),
            device=m.get("device", "auto"),
            imgsz=m.get("imgsz", 640),
            conf=m.get("conf", cfg.get("conf_thresh", 0.25)),
            iou=m.get("iou", cfg.get("iou_thresh", 0.45)),
        )
        controller = YOLOEController(detector)
        return controller
    else:
        raise ValueError(f"Unknown detector backend: {backend}")


def build_captioner(cfg):
    m = cfg["captioner"]["blip"]
    return BLIPCaptioner(model_name=m["model_name"], device=m["device"], fp16=m["fp16"]) 


def build_vqa(cfg):
    vqa_cfg = cfg["vqa"]
    backend = vqa_cfg.get("backend", "blip_vqa")
    if backend == "qwenvl":
        m = vqa_cfg["qwenvl"]
        return QwenVL(model_name=m["model_name"], device=m["device"], fp16=m.get("fp16", True)) 
    elif backend == "blip_vqa":
        m = vqa_cfg["blip_vqa"]
        return BLIPVQA(model_name=m["model_name"], device=m["device"], fp16=m.get("fp16", True)) 
    elif backend == "smolvlm2":
        m = vqa_cfg["smolvlm2"]
        return SmolVLM2VQA(
            model_name=m.get("model_name", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
            device=m.get("device", "auto"),
            dtype=None,
        ) 
    else:
        raise ValueError(f"Unknown VQA backend: {backend}")


def build_segmenter(cfg):
    seg_cfg = cfg.get("segmenter", {})
    backend = seg_cfg.get("backend")
    if not backend or backend in ("none", "disabled", "off"):
        return None
    if backend == "yolo_e":
        return None
    params = seg_cfg.get(backend, {})
    try:
        segmenter = SAM2Segmenter(backend=backend, **params)
    except Exception as e:
        print(f"[segmenter] failed to init '{backend}': {e}")
        if backend != "sam_v1":
            try:
                segmenter = SAM2Segmenter(backend="sam_v1", **seg_cfg.get("sam_v1", {}))
                print("[segmenter] fallback to sam_v1 initialized")
            except Exception as e2:
                print(f"[segmenter] sam_v1 fallback failed: {e2}")
                segmenter = None
        else:
            segmenter = None
    return segmenter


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
            count = float((mask > 0).sum())
        except Exception:
            try:
                count = float(mask.astype(bool).sum())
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


def run_realtime(cfg_path="config/default.yaml", models_path="config/models.yaml", overrides=None):
    cfg = yaml.safe_load(open(cfg_path))
    mc = yaml.safe_load(open(models_path))

    apply_overrides(cfg, mc, overrides)

    device = get_device(cfg["device"]) 
    cap = open_source(cfg["source"], cfg["webcam_index"])

    detector = build_detector({"detector": mc["detector"], **cfg})
    detector_controller = detector if isinstance(detector, YOLOEController) else None
    if detector_controller is not None:
        print("[detector] YOLOE backend ready (prompt-free disabled by default)")
    captioner = build_captioner({"captioner": mc["captioner"]})
    try:
        vqa = build_vqa({"vqa": mc["vqa"]})
        print("[chat] VQA backend active")
    except Exception as e:
        print(f"[chat] failed to init VQA: {e}")
        vqa = None
    segmenter = None if detector_controller is not None else build_segmenter(mc)
    if segmenter is not None:
        print(f"[segmenter] backend active: {segmenter.backend}")
    else:
        print("[segmenter] backend active: none")

    perf = cfg.get("performance", {})
    det_period = max(0.05, float(perf.get("detector_period_ms", 200)) / 1000.0)
    seg_period = max(0.05, float(perf.get("segmenter_period_ms", 500)) / 1000.0)

    fps = FPSTracker()
    scene_caption_txt = None
    frame_count = 0
    dets = []
    masks = []
    last_det_ts = 0.0
    last_seg_ts = 0.0
    mask_color = (0, 255, 0)
    mask_alpha = 0.35
    show_masks = bool(cfg.get("visualize", {}).get("show_masks", False))
    chat_text = None
    chat_time = 0.0

    print("[controls] ESC=quit | c=chat about scene | m=toggle masks")

    while True:
        frame = read_frame(cap)
        if frame is None: break
        fps.tick()

        now = time.time()
        state_snapshot = detector_controller.get_state_snapshot() if detector_controller is not None else None
        seg_summary = ""
        if now - last_det_ts >= det_period or not dets:
            if detector_controller is not None:
                outputs = detector(frame)
                last_det_ts = now
                dets = outputs
                if state_snapshot and (state_snapshot.segment_enabled or show_masks):
                    masks = [np.asarray(d.get("mask"), dtype=bool) for d in dets if d.get("mask") is not None]
                else:
                    masks = []
            else:
                dets = detector(frame)
                last_det_ts = now

        if detector_controller is not None:
            if state_snapshot and state_snapshot.segment_enabled:
                show_masks = True
            seg_summary = detector_controller.get_segmentation_summary()
        else:
            seg_summary = ""

        if (segmenter is not None and show_masks
                and (now - last_seg_ts >= seg_period or not masks)):
            boxes = [d.get("box") for d in dets]
            if boxes:
                try:
                    masks = segmenter.masks_from_boxes(frame, boxes)
                except Exception as e:
                    print(f"[segmenter] mask computation failed: {e}")
                    masks = []
            else:
                masks = []
            last_seg_ts = now

        if detector_controller is None and show_masks and masks:
            seg_summary = _build_segmentation_context(dets, masks, frame.shape)
        # Refresh the scene caption every ~12 frames (~2-3x/sec depending on speed)
        if cfg["caption"]["do_scene"] and (frame_count % 12 == 0):
            scene_caption_txt = captioner.caption_from_bgr(
                frame, max_new_tokens=cfg["caption"]["max_new_tokens"]
            )

        canvas = frame.copy()
        if show_masks and masks:
            for mask in masks:
                canvas = overlay_mask(canvas, mask, color=mask_color, alpha=mask_alpha)
        if cfg["visualize"]["show_boxes"]:
            for d in dets:
                canvas = draw_box_label(canvas, d["box"], d["label"], d["score"])

        if show_masks:
            if detector_controller is not None:
                if state_snapshot and state_snapshot.segment_enabled:
                    masks_info = str(len(masks)) if masks else "0"
                else:
                    masks_info = "off"
            elif segmenter is None:
                masks_info = "no-seg"
            else:
                masks_info = str(len(masks)) if masks else "0"
        else:
            masks_info = "off"
        banner = f"Detections: {len(dets)}  |  Masks: {masks_info}"
        canvas = put_caption(canvas, banner, org=(10,24))

        if cfg["visualize"]["show_scene_caption"] and scene_caption_txt:
            canvas = put_caption(canvas, f"Scene: {scene_caption_txt}", org=(10,52))
        if seg_summary:
            canvas = put_caption(canvas, seg_summary, org=(10,76))

        if chat_text:
            if time.time() - chat_time < 10.0:
                canvas = put_caption(canvas, chat_text, org=(10, canvas.shape[0] - 24))
            else:
                chat_text = None

        fps.tock()
        if cfg["visualize"]["show_fps"]:
            canvas = put_fps(canvas, fps.fps)

        cv2.imshow("VL Realtime (Boxes + Masks + Scene Caption)", canvas)
        key = cv2.waitKey(1) & 0xFF
        frame_count += 1
        if key == 27:  # ESC
            break
        elif key == ord('m'):
            show_masks = not show_masks
            if not show_masks:
                masks = []
            last_seg_ts = 0.0
            status = "on" if show_masks else "off"
            print(f"[masks] overlay {status}")

        elif key == ord('c'):
            if vqa is None:
                print("[chat] VQA backend unavailable.")
            else:
                try:
                    question_text = input("\n[chat] Ask about the scene (empty to cancel): ").strip()
                except EOFError:
                    question_text = ""
                if question_text:
                    control_ack = detector_controller.handle_chat_command(question_text) if detector_controller is not None else []
                    seg_context = seg_summary if (detector_controller is not None and seg_summary) else _build_segmentation_context(dets, masks, frame.shape)
                    prompt = question_text
                    if seg_context:
                        prompt = f"{seg_context}\nUse this context to answer the question: {question_text}"
                    answer = vqa.answer_from_bgr(
                        frame,
                        prompt,
                        max_new_tokens=128,
                        temperature=0.8,
                        top_p=0.9,
                        top_k=50,
                        repetition_penalty=1.1,
                        do_sample=True,
                    )
                    ack_text = " | ".join(control_ack) if control_ack else ""
                    if ack_text:
                        print(f"[control] {ack_text}")
                    chat_fragments = [f"Q: {question_text}", f"A: {answer}"]
                    if ack_text:
                        chat_fragments.append(ack_text)
                    chat_text = " | ".join(chat_fragments)
                    chat_time = time.time()
                    print(f"[chat] {answer}")
                    if detector_controller is not None:
                        state_snapshot = detector_controller.get_state_snapshot()
                        if state_snapshot.segment_enabled:
                            show_masks = True

                    if detector_controller is not None:
                        state_snapshot = detector_controller.get_state_snapshot()
                        if state_snapshot.segment_enabled:
                            show_masks = True

    cap.release()
    cv2.destroyAllWindows()
