from typing import Optional

import torch
from PIL import Image
import numpy as np
from transformers import AutoModelForImageTextToText, AutoProcessor


def _select_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmolVLM2VQA:
    """SmolVLM2 2.2B Instruct vision-language model wrapper."""

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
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
        """Generate an answer given a BGR frame and a textual question."""
        if bgr is None:
            return ""
        image = Image.fromarray(bgr[:, :, ::-1])
        inputs = self.processor(
            text=[question],
            images=[image],
            return_tensors="pt",
        ).to(self.device)

        generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        output_ids = self.model.generate(**inputs, **generation_kwargs)
        answer = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return answer.strip()


__all__ = ["SmolVLM2VQA"]
