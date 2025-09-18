from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:  # Preferred backend (available in newer Ultralytics versions)
    from ultralytics import YOLOE as _UltralyticsYOLOEClass  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _UltralyticsYOLOEClass = None

try:  # Fallback backend
    from ultralytics import YOLO as _UltralyticsYOLOClass
    _YOLO_IMPORT_ERROR = None
except ImportError as _exc:  # pragma: no cover - defensive
    _UltralyticsYOLOClass = None
    _YOLO_IMPORT_ERROR = _exc

try:  # Optional text-capable backend (YOLO-World)
    from ultralytics.models import YOLOWorld as _UltralyticsYOLOWorldClass  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    _UltralyticsYOLOWorldClass = None

from src.nlp.intent import IntentAction, IntentParser, IntentResult


@dataclass
class YOLOEDetectionResult:
    box: List[float]
    label: str
    score: float
    mask: Optional[np.ndarray] = None
    area: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {"box": self.box, "label": self.label, "score": self.score}
        if self.mask is not None:
            data["mask"] = self.mask
        if self.area is not None:
            data["area"] = self.area
        return data


class YOLOEDetector:
    """Wrapper around Ultralytics YOLO/YOLO-World with optional prompt-free filtering."""

    def __init__(
        self,
        weights: str = "yoloe-11s-seg-pf.pt",
        device: str = "auto",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> None:
        self.backend = ""
        self.model = self._init_model(weights)
        self.device = None if device == "auto" else device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.current_classes: List[str] = []
        self.prompt_free_enabled = False

        try:
            self.default_names: List[str] = list(getattr(self.model, "names", []))
        except Exception:  # pragma: no cover - defensive
            self.default_names = []

    def _init_model(self, weights: str):
        if _UltralyticsYOLOEClass is not None:
            try:
                self.backend = "yoloe"
                return _UltralyticsYOLOEClass(weights)
            except Exception as exc:  # pragma: no cover - defensive fallback
                print(f"[detector] Failed to initialize YOLOE backend ({exc}); falling back to YOLO.")
        if _UltralyticsYOLOWorldClass is not None and "world" in weights:
            try:
                self.backend = "yolo_world"
                return _UltralyticsYOLOWorldClass(weights)
            except Exception as exc:  # pragma: no cover - defensive fallback
                print(f"[detector] Failed to initialize YOLOWorld backend ({exc}); falling back to YOLO.")
        if _UltralyticsYOLOClass is not None:
            self.backend = "yolo"
            return _UltralyticsYOLOClass(weights)
        raise ImportError("Ultralytics YOLO backend unavailable") from _YOLO_IMPORT_ERROR

    def __call__(self, frame: np.ndarray, segment: bool = False) -> List[YOLOEDetectionResult]:
        """Run YOLO on a frame and optionally return segmentation masks."""
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            stream=False,
            device=self.device,
        )
        if not results:
            return []
        result = results[0]
        names = result.names
        det_results: List[YOLOEDetectionResult] = []
        mask_data = None
        if segment and getattr(result, "masks", None) is not None:
            try:
                mask_data = result.masks.data.cpu().numpy()
            except Exception:  # pragma: no cover - defensive
                mask_data = None
        total = result.boxes.shape[0] if result.boxes is not None else 0
        for idx in range(total):
            box = result.boxes.xyxy[idx].cpu().tolist()
            score = float(result.boxes.conf[idx])
            cls_id = int(result.boxes.cls[idx])
            if isinstance(names, dict):
                label = names.get(cls_id, str(cls_id))
            elif isinstance(names, list) and cls_id < len(names):
                label = names[cls_id]
            else:
                label = str(cls_id)
            mask = None
            area = None
            if mask_data is not None and idx < len(mask_data):
                mask = mask_data[idx] > 0.5
                area = float(np.count_nonzero(mask))
            det_results.append(YOLOEDetectionResult(box=box, label=label, score=score, mask=mask, area=area))

        if self.current_classes and not self.prompt_free_enabled:
            wanted = {cls.lower() for cls in self.current_classes}
            det_results = [res for res in det_results if res.label.lower() in wanted]
        return det_results

    # ------------------------------------------------------------------ controls
    def set_text_classes(self, classes: Optional[Sequence[str]]) -> None:
        if not classes:
            self.current_classes = []
            self._apply_model_classes(self.default_names)
            return

        normalized = [cls.strip() for cls in classes if cls and cls.strip()]
        if not normalized:
            self.current_classes = []
            self._apply_model_classes(self.default_names)
            return
        if normalized == self.current_classes:
            return
        self._apply_model_classes(normalized)
        self.current_classes = list(normalized)

    def set_prompt_free(self, enabled: bool) -> None:
        self.prompt_free_enabled = enabled
        if enabled:
            self._apply_model_classes(self.default_names)
            self.current_classes = []
        elif self.current_classes:
            self._apply_model_classes(self.current_classes)

    def _apply_model_classes(self, classes: Optional[Sequence[str]]) -> bool:
        setter = getattr(self.model, "set_classes", None)
        if setter is None:
            return False
        try:
            if classes:
                setter(list(classes))
                return True
            if self.default_names:
                setter(list(self.default_names))
                return True
        except Exception:  # pragma: no cover - defensive
            return False
        return False

    def status_text(self) -> str:
        raise NotImplementedError  # Placeholder replaced in controller


@dataclass
class DetectionState:
    prompt_free: bool = False
    detect_classes: List[str] = field(default_factory=list)
    segment_enabled: bool = False
    segment_classes: List[str] = field(default_factory=list)

    def active(self) -> bool:
        return self.prompt_free or bool(self.detect_classes) or self.segment_enabled


class YOLOEController:
    """Stateful controller handling YOLO detection prompts, segmentation, and chat intents."""

    def __init__(self, detector: YOLOEDetector) -> None:
        self.detector = detector
        self.intent_parser = IntentParser()
        self._state = DetectionState(prompt_free=False)
        self._lock = threading.Lock()
        self._last_results: List[YOLOEDetectionResult] = []
        self._last_summary: str = ""
        self._last_summary_ts: float = 0.0

        # Monkey patch status helper so detector can reuse controller text
        detector.status_text = self.status_text  # type: ignore[attr-defined]

    def __call__(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        return [res.to_dict() for res in self._run(frame)]

    # -- External controls -----------------------------------------------------
    def handle_chat_command(self, text: str) -> List[str]:
        intent = self.intent_parser.parse(text)
        return self._apply_intent(intent)

    def begin_detection(self, objects: Sequence[str]) -> List[str]:
        return self._set_detection(list(objects))

    def clear_detection(self) -> List[str]:
        return self._clear_detection()

    def begin_tracking(self, objects: Sequence[str]) -> List[str]:
        return self._set_tracking(list(objects))

    def clear_tracking(self) -> List[str]:
        return self._clear_tracking()

    def set_prompt_free(self, enabled: bool) -> str:
        with self._lock:
            self._state.prompt_free = enabled
            detect_snapshot = list(self._state.detect_classes)
            segment_snapshot = list(self._state.segment_classes)
            if enabled:
                self._state.detect_classes = []
                self._state.segment_enabled = True
                self._state.segment_classes = []
            else:
                if not self._state.segment_classes:
                    self._state.segment_enabled = False
        self.detector.set_prompt_free(enabled)
        if enabled:
            self.detector.set_text_classes(None)
        elif detect_snapshot:
            self.detector.set_text_classes(detect_snapshot)
        elif segment_snapshot:
            self.detector.set_text_classes(segment_snapshot)
        else:
            self.detector.set_text_classes(None)
        return f"Prompt-free tracking {'enabled' if enabled else 'disabled'}."

    def toggle_prompt_free(self) -> str:
        state = self.get_state_snapshot()
        return self.set_prompt_free(not state.prompt_free)

    def status_text(self) -> str:
        state = self.get_state_snapshot()
        detect_text = ", ".join(state.detect_classes) if state.detect_classes else ("all" if state.prompt_free else "idle")
        if state.segment_enabled:
            track_text = ", ".join(state.segment_classes) if state.segment_classes else "all"
        else:
            track_text = "off"
        return f"prompt-free: {'on' if state.prompt_free else 'off'}, detecting: {detect_text}, tracking: {track_text}"

    def get_segmentation_summary(self) -> str:
        with self._lock:
            return self._last_summary

    def get_state_snapshot(self) -> DetectionState:
        with self._lock:
            return DetectionState(
                prompt_free=self._state.prompt_free,
                detect_classes=list(self._state.detect_classes),
                segment_enabled=self._state.segment_enabled,
                segment_classes=list(self._state.segment_classes),
            )

    def get_last_results(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [res.to_dict() for res in self._last_results]

    # Internal ----------------------------------------------------------------
    def _run(self, frame: np.ndarray) -> List[YOLOEDetectionResult]:
        state = self.get_state_snapshot()
        if not state.active():
            with self._lock:
                self._last_results = []
                self._last_summary = ""
            return []

        results = self.detector(frame, segment=state.segment_enabled)
        if state.segment_enabled and state.segment_classes:
            wanted = {cls.lower() for cls in state.segment_classes}
            results = [res for res in results if res.label.lower() in wanted]

        summary = self._build_summary(results, frame.shape) if state.segment_enabled else ""
        with self._lock:
            self._last_results = results
            self._last_summary = summary
            self._last_summary_ts = time.time()
        return results

    def _build_summary(self, results: List[YOLOEDetectionResult], shape: Sequence[int]) -> str:
        if not results or len(shape) < 2:
            return ""
        total_pixels = float(shape[0] * shape[1]) if shape[0] and shape[1] else 1.0
        parts: List[str] = []
        for res in results:
            if res.mask is None or res.area is None or res.area <= 0:
                continue
            share = max(0.0, min(100.0, (res.area / total_pixels) * 100.0))
            parts.append(f"{res.label} (~{share:.1f}% area)")
            if len(parts) >= 5:
                break
        if not parts:
            return ""
        return "Segmentation summary: " + "; ".join(parts) + "."

    def _apply_intent(self, intent: IntentResult) -> List[str]:
        if not intent.actions:
            return []
        acknowledgements: List[str] = []
        for action in intent.actions:
            if action == IntentAction.STATUS:
                acknowledgements.append(self.status_text())
            elif action == IntentAction.PROMPT_FREE_ON:
                acknowledgements.append(self.set_prompt_free(True))
            elif action == IntentAction.PROMPT_FREE_OFF:
                acknowledgements.append(self.set_prompt_free(False))
            elif action == IntentAction.STOP_DETECTION:
                acknowledgements.extend(self._clear_detection())
            elif action == IntentAction.STOP_TRACKING:
                acknowledgements.extend(self._clear_tracking())
            elif action == IntentAction.DETECT:
                acknowledgements.extend(self._set_detection(intent.detect_objects))
            elif action == IntentAction.TRACK:
                acknowledgements.extend(self._set_tracking(intent.track_objects))
        return [ack for ack in acknowledgements if ack]

    def _set_detection(self, objects: List[str]) -> List[str]:
        cleaned = [obj.strip() for obj in objects if obj and obj.strip()]
        if not cleaned:
            return ["Please specify which objects to detect."]
        with self._lock:
            self._state.detect_classes = list(cleaned)
            self._state.prompt_free = False
        self.detector.set_text_classes(cleaned)
        self.detector.set_prompt_free(False)
        return ["Detecting: " + ", ".join(cleaned)]

    def _clear_detection(self) -> List[str]:
        with self._lock:
            self._state.detect_classes = []
            if not self._state.prompt_free and not self._state.segment_classes:
                self._state.segment_enabled = False
        self.detector.set_text_classes(None)
        if not self.get_state_snapshot().prompt_free:
            self.detector.set_prompt_free(False)
        return ["Detection disabled."]

    def _set_tracking(self, objects: List[str]) -> List[str]:
        acknowledgements: List[str] = []
        cleaned = [obj.strip() for obj in objects if obj and obj.strip()]
        with self._lock:
            if cleaned:
                self._state.segment_enabled = True
                self._state.segment_classes = list(cleaned)
                if not self._state.detect_classes:
                    self._state.detect_classes = list(cleaned)
                self._state.prompt_free = False
                acknowledgements.append("Tracking: " + ", ".join(cleaned))
            else:
                self._state.segment_enabled = True
                self._state.segment_classes = []
                self._state.prompt_free = True
                acknowledgements.append("Tracking enabled for all detected objects.")
        if cleaned:
            self.detector.set_text_classes(cleaned)
            self.detector.set_prompt_free(False)
        else:
            self.detector.set_text_classes(None)
            self.detector.set_prompt_free(True)
        return acknowledgements

    def _clear_tracking(self) -> List[str]:
        with self._lock:
            self._state.segment_enabled = False
            self._state.segment_classes = []
            if not self._state.detect_classes:
                self._state.prompt_free = False
        if not self.get_state_snapshot().prompt_free:
            self.detector.set_prompt_free(False)
        return ["Tracking disabled."]


__all__ = ["YOLOEDetector", "YOLOEController"]
