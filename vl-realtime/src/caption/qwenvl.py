import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq, AutoModelForCausalLM


class QwenVL:
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", device="auto", fp16=True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        # Processor handles both chat template and image preproc
        self.processor = AutoProcessor.from_pretrained(model_name)
        model = None
        # Prefer Vision2Seq implementation available in newer Transformers
        try:
            model = AutoModelForVision2Seq.from_pretrained(model_name, dtype=dtype)
        except Exception:
            # Fallback to CausalLM (older integration) if needed
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True)
        self.model = model.to(device).eval()

    @torch.no_grad()
    def answer_from_bgr(
        self,
        bgr,
        question: str,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        resize_shorter: int | None = None,
    ):
        # Optional resize to speed up VLM inference
        if resize_shorter is not None:
            h, w = bgr.shape[:2]
            max_side = max(h, w)
            if max_side > resize_shorter:
                scale = resize_shorter / float(max_side)
                nw, nh = int(round(w * scale)), int(round(h * scale))
                import cv2
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(bgr[:, :, ::-1])  # BGR->RGB
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": question},
                ],
            }
        ]
        # Build chat prompt and inputs
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        # Only decode newly generated tokens (exclude the prompt)
        gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        answer = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return answer.strip()
