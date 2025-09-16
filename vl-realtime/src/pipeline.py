import yaml, cv2
from src.utils import FPSTracker, get_device
from src.capture import open_source, read_frame
from src.visualize import draw_box_label, put_caption, put_fps
from src.detector.yolo_v8 import YOLOv8Detector
from src.caption.blip import BLIPCaptioner
from src.caption.blip_vqa import BLIPVQA
from src.caption.qwenvl import QwenVL


def build_detector(cfg):
    m = cfg["detector"]["yolo_v8"]
    return YOLOv8Detector(weights=m["weights"], conf=cfg["conf_thresh"], iou=cfg["iou_thresh"], imgsz=m.get("imgsz", 640))


def build_captioner(cfg):
    m = cfg["captioner"]["blip"]
    return BLIPCaptioner(model_name=m["model_name"], device=m["device"], fp16=m["fp16"]) 


def build_vqa(cfg):
    vqa_cfg = cfg["vqa"]
    backend = vqa_cfg.get("backend", "blip_vqa")
    if backend == "qwenvl":
        m = vqa_cfg["qwenvl"]
        return QwenVL(model_name=m["model_name"], device=m["device"], fp16=m["fp16"]) 
    elif backend == "blip_vqa":
        m = vqa_cfg["blip_vqa"]
        return BLIPVQA(model_name=m["model_name"], device=m["device"], fp16=m["fp16"]) 
    else:
        raise ValueError(f"Unknown VQA backend: {backend}")


def run_realtime(cfg_path="config/default.yaml", models_path="config/models.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    mc = yaml.safe_load(open(models_path))

    device = get_device(cfg["device"]) 
    cap = open_source(cfg["source"], cfg["webcam_index"])

    detector = build_detector({"detector": mc["detector"], **cfg})
    captioner = build_captioner({"captioner": mc["captioner"]})

    fps = FPSTracker()
    scene_caption_txt = None
    frame_count = 0

    while True:
        frame = read_frame(cap)
        if frame is None: break
        fps.tick()

        dets = detector(frame)

        # Refresh the scene caption every ~12 frames (~2-3x/sec depending on speed)
        if cfg["caption"]["do_scene"] and (frame_count % 12 == 0):
            scene_caption_txt = captioner.caption_from_bgr(
                frame, max_new_tokens=cfg["caption"]["max_new_tokens"]
            )

        canvas = frame.copy()
        if cfg["visualize"]["show_boxes"]:
            for d in dets:
                canvas = draw_box_label(canvas, d["box"], d["label"], d["score"])
        if cfg["visualize"]["show_scene_caption"] and scene_caption_txt:
            canvas = put_caption(canvas, f"Scene: {scene_caption_txt}", org=(10,30))

        fps.tock()
        if cfg["visualize"]["show_fps"]:
            canvas = put_fps(canvas, fps.fps)

        cv2.imshow("VL Realtime (Boxes + Scene Caption)", canvas)
        frame_count += 1
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
