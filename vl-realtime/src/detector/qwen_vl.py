import json
import re
from typing import List, Dict, Any

import torch
from PIL import Image
import cv2

from src.caption.qwenvl import QwenVL


class QwenVLBBoxDetector:
    """
    Zero-shot object detector using Qwen2-VL.
    Prompts the model to return a strict JSON list of boxes with labels.
    Boxes are absolute pixel coordinates [x1, y1, x2, y2].
    """

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct", device: str = "auto", fp16: bool = True, max_objects: int = 8,
                 resize_shorter: int | None = 768, max_new_tokens: int = 128, temperature: float = 0.2, top_p: float = 0.8,
                 top_k: int = 40, repetition_penalty: float = 1.05, do_sample: bool = True):
        self.vl = QwenVL(model_name=model_name, device=device, fp16=fp16)
        self.max_objects = max_objects
        self.resize_shorter = resize_shorter
        self.gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
        )

    @torch.no_grad()
    def __call__(self, bgr) -> List[Dict[str, Any]]:
        h, w = bgr.shape[:2]
        # Optional resize for faster inference
        rw, rh = w, h
        bgr_in = bgr
        if self.resize_shorter is not None:
            max_side = max(h, w)
            if max_side > self.resize_shorter:
                scale = self.resize_shorter / float(max_side)
                rw, rh = int(round(w * scale)), int(round(h * scale))
                bgr_in = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        prompt = (
            f"You are a vision detection engine. Detect up to {self.max_objects} distinct objects in the image. "
            f"Return STRICT JSON array ONLY (no markdown, no code fences, no extra text) as a list of objects, each with: "
            f"'box' [x1, y1, x2, y2] in absolute pixels (0<=x1<x2<={rw}, 0<=y1<y2<={rh}), "
            f"'label' string (short commonly used class), and 'score' float 0-1. "
            "Example: [{\"box\":[10,20,100,120],\"label\":\"person\",\"score\":0.87}]"
        )
        # Generate with configured sampling params
        text = self.vl.answer_from_bgr(
            bgr_in,
            question=prompt,
            resize_shorter=None,
            **self.gen_kwargs,
        )

        # Extract a JSON array robustly
        data = self._parse_detections_json(text)
        if not isinstance(data, list):
            return []

        out = []
        sx = w / float(rw)
        sy = h / float(rh)
        for item in data:
            try:
                box = [int(max(0, min(w, round(item["box"][0] * sx)))),
                       int(max(0, min(h, round(item["box"][1] * sy)))),
                       int(max(0, min(w, round(item["box"][2] * sx)))),
                       int(max(0, min(h, round(item["box"][3] * sy))))]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                label = str(item.get("label", "object"))
                score = float(item.get("score", 0.5))
                out.append({"box": box, "label": label, "score": score})
            except Exception:
                continue
        return out

    @staticmethod
    def _parse_detections_json(text: str):
        # Remove common markdown code fences
        t = text.strip()
        t = t.replace("```json", "").replace("```", "").strip()
        # Find first balanced JSON array
        start = t.find('[')
        if start != -1:
            depth = 0
            for i, ch in enumerate(t[start:], start=start):
                if ch == '[':
                    depth += 1
                elif ch == ']':
                    depth -= 1
                    if depth == 0:
                        candidate = t[start:i+1]
                        try:
                            return json.loads(candidate)
                        except Exception:
                            pass
        # Fallback: try to load the whole string
        try:
            return json.loads(t)
        except Exception:
            pass
        # Last resort: tolerate Python-like lists with single quotes
        try:
            import ast
            obj = ast.literal_eval(t)
            return obj
        except Exception:
            return []
