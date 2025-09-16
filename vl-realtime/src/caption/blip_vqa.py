import torch
from PIL import Image
from transformers import BlipForQuestionAnswering, BlipProcessor


class BLIPVQA:
    def __init__(self, model_name="Salesforce/blip-vqa-base", device="auto", fp16=True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        self.processor = BlipProcessor.from_pretrained(model_name)
        # Use new kw name 'dtype' (torch_dtype is deprecated)
        self.model = BlipForQuestionAnswering.from_pretrained(
            model_name, dtype=dtype
        ).to(device).eval()

    @torch.no_grad()
    def answer_from_bgr(self, bgr, question: str, max_new_tokens: int = 20):
        img = Image.fromarray(bgr[:, :, ::-1])  # BGR->RGB
        inputs = self.processor(images=img, text=question, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.processor.decode(out[0], skip_special_tokens=True)
