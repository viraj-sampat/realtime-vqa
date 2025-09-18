from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Sequence

try:  # pragma: no cover - optional dependency
    from transformers import pipeline
except Exception:  # pragma: no cover
    pipeline = None  # type: ignore


class IntentAction(Enum):
    DETECT = auto()
    TRACK = auto()
    STOP_DETECTION = auto()
    STOP_TRACKING = auto()
    PROMPT_FREE_ON = auto()
    PROMPT_FREE_OFF = auto()
    STATUS = auto()


@dataclass
class IntentResult:
    actions: List[IntentAction]
    detect_objects: List[str]
    track_objects: List[str]


_STOPWORDS = {
    "the",
    "a",
    "an",
    "object",
    "objects",
    "thing",
    "things",
    "scene",
    "everything",
    "anything",
    "please",
    "me",
    "can",
    "you",
    "to",
    "and",
    "for",
    "all",
}

_DETECT_KEYWORDS = ["detect", "find", "locate", "show", "identify", "look for"]
_TRACK_KEYWORDS = ["track", "segment", "follow", "monitor", "keep track", "watch"]


def _normalize_tokens(values: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for value in values:
        cleaned = re.sub(r"[^a-zA-Z0-9 ]", "", value.lower()).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            continue
        if cleaned.endswith("s") and len(cleaned) > 3:
            cleaned = cleaned[:-1]
        if cleaned not in tokens:
            tokens.append(cleaned)
    return tokens


def _extract_objects(text: str, keywords: Sequence[str]) -> List[str]:
    text_l = text.lower()
    for kw in keywords:
        if kw in text_l:
            idx = text_l.index(kw) + len(kw)
            fragment = text_l[idx:]
            for stop in ["?", ".", "!", "\n"]:
                if stop in fragment:
                    fragment = fragment.split(stop, 1)[0]
            for tail in ["for me", "please", "now", "thanks", "thank you"]:
                fragment = fragment.replace(tail, "")
            pieces = re.split(r",| and | & |/", fragment)
            collected: List[str] = []
            for piece in pieces:
                cleaned = " ".join(
                    w for w in re.sub(r"[^a-zA-Z0-9 ]", "", piece).split() if w and w not in _STOPWORDS
                )
                if cleaned:
                    collected.append(cleaned)
            return _normalize_tokens(collected)
    return []


class IntentParser:
    """Zero-shot + heuristic intent parser for chat driven detection commands."""

    def __init__(self) -> None:
        self._label_map = {
            "request detection": IntentAction.DETECT,
            "request tracking": IntentAction.TRACK,
            "stop detection": IntentAction.STOP_DETECTION,
            "stop tracking": IntentAction.STOP_TRACKING,
            "enable prompt-free detection": IntentAction.PROMPT_FREE_ON,
            "disable prompt-free detection": IntentAction.PROMPT_FREE_OFF,
            "ask for detection status": IntentAction.STATUS,
        }
        self._classifier = None
        if pipeline is not None:
            try:
                self._classifier = pipeline(
                    "zero-shot-classification",
                    model="MoritzLaurer/mMiniLMv2-L6-mnli",
                )
            except Exception as exc:  # pragma: no cover
                print(f"[intent] zero-shot classifier unavailable: {exc}; falling back to keyword parsing.")
                self._classifier = None

    def parse(self, text: str) -> IntentResult:
        text = text.strip()
        if not text:
            return IntentResult(actions=[], detect_objects=[], track_objects=[])

        actions: List[IntentAction] = []
        if self._classifier is not None:
            candidate_labels = list(self._label_map.keys())
            result = self._classifier(
                text,
                candidate_labels,
                multi_label=True,
                hypothesis_template="This request is about {}.",
            )
            labels = result["labels"]
            scores = result["scores"]
            for label, score in zip(labels, scores):
                mapped = self._label_map[label]
                if score >= 0.4 or (label == labels[0] and score >= 0.3):
                    actions.append(mapped)
            actions = list(dict.fromkeys(actions))

        if not actions:
            actions = self._fallback_actions(text)

        detect_objects: List[str] = []
        track_objects: List[str] = []
        if IntentAction.DETECT in actions:
            detect_objects = _extract_objects(text, _DETECT_KEYWORDS)
        if IntentAction.TRACK in actions:
            track_objects = _extract_objects(text, _TRACK_KEYWORDS)

        return IntentResult(actions=actions, detect_objects=detect_objects, track_objects=track_objects)

    @staticmethod
    def _fallback_actions(text: str) -> List[IntentAction]:
        text_l = text.lower()
        actions: List[IntentAction] = []
        if any(keyword in text_l for keyword in ["detect", "find", "locate", "identify", "show"]):
            actions.append(IntentAction.DETECT)
        if any(keyword in text_l for keyword in ["track", "segment", "monitor", "follow"]):
            actions.append(IntentAction.TRACK)
        if "stop detection" in text_l or "clear detection" in text_l:
            actions.append(IntentAction.STOP_DETECTION)
        if "stop tracking" in text_l or "stop segment" in text_l or "cancel tracking" in text_l:
            actions.append(IntentAction.STOP_TRACKING)
        if any(phrase in text_l for phrase in ["prompt-free on", "enable prompt free", "detect everything"]):
            actions.append(IntentAction.PROMPT_FREE_ON)
        if any(phrase in text_l for phrase in ["prompt-free off", "disable prompt free", "stop detecting everything"]):
            actions.append(IntentAction.PROMPT_FREE_OFF)
        if any(phrase in text_l for phrase in ["what are you detecting", "status", "what are you tracking"]):
            actions.append(IntentAction.STATUS)
        return list(dict.fromkeys(actions))


__all__ = ["IntentParser", "IntentAction", "IntentResult"]
