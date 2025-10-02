from typing import Optional, Sequence

import torch
from PIL import Image
import numpy as np
from threading import Thread
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)


def _trim_to_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    trailing = {"\"", "'", " ", ")", "]", "}"}
    end_idx = len(text) - 1
    while end_idx >= 0 and text[end_idx] in trailing:
        end_idx -= 1
    for idx in range(end_idx, -1, -1):
        if text[idx] in ".?!":
            return text[: idx + 1].strip()
    return text


class SentenceEndStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, min_generated_tokens: int = 8):
        self.tokenizer = tokenizer
        self.min_generated_tokens = max(1, min_generated_tokens)
        self.prompt_len = 0

    def set_prompt_len(self, prompt_len: int) -> None:
        self.prompt_len = max(0, int(prompt_len))

    def __call__(self, input_ids, scores) -> bool:
        if self.prompt_len <= 0:
            return False
        generated_len = input_ids.shape[1] - self.prompt_len
        if generated_len < self.min_generated_tokens:
            return False
        decoded = self.tokenizer.decode(
            input_ids[0][self.prompt_len:], skip_special_tokens=True
        ).strip()
        if not decoded:
            return False
        return decoded.endswith((".", "!", "?"))


def _select_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmolVLM2VQA:
    """SmolVLM2 500M Video Instruct vision-language model wrapper."""

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        device: str = "auto",
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.device = _select_device(device)
        if dtype is None:
            if self.device.type == "cuda":
                if torch.cuda.is_bf16_supported():
                    dtype = torch.bfloat16
                else:
                    dtype = torch.float16
            else:
                dtype = torch.float32
        self.dtype = dtype

        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None and hasattr(self.processor, "tokenizer"):
            tokenizer = self.processor.tokenizer
        if tokenizer is None and hasattr(self.processor, "decode"):
            tokenizer = self.processor
        if tokenizer is None:
            raise ValueError("Processor does not expose a tokenizer with decode().")
        self.tokenizer = tokenizer

    def _prepare_generation(
        self,
        frames: Sequence["np.ndarray"],
        question: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        do_sample: bool,
    ):
        images = []
        for frame in frames:
            if frame is None:
                continue
            try:
                images.append(Image.fromarray(frame[:, :, ::-1]))
            except Exception:
                continue
        if not images:
            return None

        user_prompt = str(question or "").strip()
        if not user_prompt:
            user_prompt = "Describe the current scene."

        message_content = [{"type": "image", "image": image} for image in images]
        message_content.append({"type": "text", "text": user_prompt})
        messages = [
            {
                "role": "user",
                "content": message_content,
            }
        ]

        chat_prompt = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(
            text=[chat_prompt],
            images=images,
            return_tensors="pt",
        ).to(self.device)

        if self.dtype is not None:
            for key, value in inputs.items():
                if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
                    inputs[key] = value.to(dtype=self.dtype)

        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        prompt_len = inputs["input_ids"].shape[-1]
        min_tokens = max(4, min(max_new_tokens, 16))
        criteria = SentenceEndStoppingCriteria(self.tokenizer, min_tokens)
        criteria.set_prompt_len(prompt_len)
        stopping = StoppingCriteriaList([criteria])
        return inputs, generation_kwargs, stopping

    @torch.no_grad()
    def answer_from_frames(
        self,
        frames: Sequence["np.ndarray"],
        question: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        do_sample: bool = True,
    ) -> str:
        prepared = self._prepare_generation(
            frames,
            question,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            do_sample,
        )
        if prepared is None:
            return ""
        inputs, generation_kwargs, stopping = prepared
        output_ids = self.model.generate(
            **inputs,
            **generation_kwargs,
            stopping_criteria=stopping,
        )
        input_len = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[:, input_len:]
        if generated_ids.numel() == 0:
            generated_ids = output_ids
        answer = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return _trim_to_sentence(answer)

    def stream_answer_from_frames(
        self,
        frames: Sequence["np.ndarray"],
        question: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        do_sample: bool = True,
    ):
        prepared = self._prepare_generation(
            frames,
            question,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            do_sample,
        )
        if prepared is None:
            return
        inputs, generation_kwargs, stopping = prepared
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs = generation_kwargs.copy()
        gen_kwargs.update(stopping_criteria=stopping, streamer=streamer)

        def _run_generate():
            self.model.generate(**inputs, **gen_kwargs)

        thread = Thread(target=_run_generate, daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join()

    @torch.no_grad()
    def answer_from_bgr(
        self,
        bgr: "np.ndarray",
        question: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        do_sample: bool = True,
    ) -> str:
        if bgr is None:
            return ""
        return self.answer_from_frames(
            [bgr],
            question,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
        )


__all__ = ["SmolVLM2VQA"]
