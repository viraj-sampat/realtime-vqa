import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


class BLIPCaptioner:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base", device="auto", fp16=True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device).eval()

    @torch.no_grad()
    def caption_from_bgr(self, bgr, max_new_tokens=20):
        img = Image.fromarray(bgr[:, :, ::-1])  # BGR->RGB
        inputs = self.processor(img, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.processor.decode(out[0], skip_special_tokens=True)
