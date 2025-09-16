import numpy as np
import torch
import cv2


class SAM2Segmenter:
    """
    Segmenter using SAM 2.1 if installed (sam2), otherwise falls back to SAM v1 (segment-anything).
    Provides mask-from-box prompt: given boxes, returns binary masks aligned to the image.
    """

    def __init__(self, backend="sam2", device="auto", fp16=True, **kwargs):
        self.backend = backend
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.fp16 = fp16
        self.max_side = kwargs.get("max_side", None)
        self._sam2 = None
        self._sam2_predictor = None
        self._sam1_predictor = None

        if backend == "sam2":
            try:
                from sam2.build_sam2 import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                model_cfg = kwargs.get("model_cfg")
                checkpoint = kwargs.get("checkpoint")
                if not model_cfg or not checkpoint:
                    raise ValueError("sam2 requires 'model_cfg' and 'checkpoint' paths")
                sam2 = build_sam2(model_cfg, checkpoint)
                self._sam2_predictor = SAM2ImagePredictor(sam2)
                self._sam2 = True
            except Exception:
                self.backend = "sam_v1"

        if self.backend == "sam_v1":
            # Fallback to SAM v1
            from segment_anything import sam_model_registry, SamPredictor

            model_type = kwargs.get("model_type", "vit_h")
            checkpoint = kwargs.get("checkpoint")
            if not checkpoint:
                raise ValueError("sam_v1 requires 'checkpoint' path")
            sam = sam_model_registry[model_type](checkpoint=checkpoint)
            if self.device == "cuda":
                dtype = torch.float16 if self.fp16 else torch.float32
                sam.to(device=self.device, dtype=dtype)
            self._sam1_predictor = SamPredictor(sam)

    def masks_from_boxes(self, bgr: np.ndarray, boxes):
        """Return list of boolean masks (H,W) for each box in `boxes`."""
        H, W = bgr.shape[:2]
        rw, rh = W, H
        bgr_in = bgr
        # Optional resize for speed
        if self.max_side is not None:
            mside = max(H, W)
            if mside > self.max_side:
                scale = self.max_side / float(mside)
                rw, rh = int(round(W * scale)), int(round(H * scale))
                bgr_in = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        if self.backend == "sam2" and self._sam2_predictor is not None:
            self._sam2_predictor.set_image(bgr_in[:, :, ::-1])  # SAM2 expects RGB
            out = []
            for box in boxes:
                # scale box to resized space if any
                sx = rw / float(W)
                sy = rh / float(H)
                x1, y1, x2, y2 = box
                x1 = int(round(x1 * sx)); y1 = int(round(y1 * sy)); x2 = int(round(x2 * sx)); y2 = int(round(y2 * sy))
                x1 = max(0, min(rw - 1, x1)); y1 = max(0, min(rh - 1, y1))
                x2 = max(0, min(rw - 1, x2)); y2 = max(0, min(rh - 1, y2))
                if x2 <= x1 or y2 <= y1:
                    out.append(np.zeros((H, W), dtype=bool))
                    continue
                # SAM2 API: returns dict with masks as np arrays; adjust if API differs
                res = self._sam2_predictor.predict(box=np.array([x1, y1, x2, y2]))
                # pick the highest scoring mask if multiple
                if isinstance(res, dict) and "masks" in res:
                    masks = res["masks"]
                else:
                    masks = res
                if isinstance(masks, list):
                    m = masks[0]
                else:
                    m = masks
                m = np.array(m)
                # Resize mask back to original frame size if resized
                if (rh, rw) != (H, W):
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                m = m.astype(bool)
                out.append(m)
            return out

        # SAM v1 fallback
        self._sam1_predictor.set_image(bgr_in[:, :, ::-1])  # expects RGB
        out = []
        for box in boxes:
            sx = rw / float(W)
            sy = rh / float(H)
            x1, y1, x2, y2 = box
            x1 = int(round(x1 * sx)); y1 = int(round(y1 * sy)); x2 = int(round(x2 * sx)); y2 = int(round(y2 * sy))
            x1 = max(0, min(rw - 1, x1)); y1 = max(0, min(rh - 1, y1))
            x2 = max(0, min(rw - 1, x2)); y2 = max(0, min(rh - 1, y2))
            if x2 <= x1 or y2 <= y1:
                out.append(np.zeros((H, W), dtype=bool))
                continue
            masks, scores, _ = self._sam1_predictor.predict(
                box=np.array([x1, y1, x2, y2]),
                multimask_output=True,
            )
            # pick best mask
            idx = int(np.argmax(scores))
            m = masks[idx]
            if (rh, rw) != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            out.append(m > 0)
        return out
