import cv2
import numpy as np


def draw_box_label(frame, box, label, score=None, color=(0,255,0)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    text = f"{label}" + (f" {score:.2f}" if score is not None else "")
    cv2.putText(frame, text, (x1, max(0, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def put_caption(frame, text, org=(10,30)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return frame


def put_fps(frame, fps):
    h = frame.shape[0]
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return frame


def overlay_mask(frame, mask, color=(0, 255, 0), alpha=0.4):
    if mask.dtype != bool:
        mask = mask.astype(bool)
    overlay = frame.copy()
    overlay[mask] = (
        (1 - alpha) * overlay[mask] + alpha * np.array(color, dtype=np.float32)
    ).astype(np.uint8)
    return overlay
