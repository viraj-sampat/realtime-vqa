import io, cv2, yaml, uvicorn
import numpy as np
from fastapi import FastAPI, UploadFile, File
from src.pipeline import build_detector, build_captioner


app = FastAPI()
_cfg = yaml.safe_load(open("config/default.yaml"))
_models = yaml.safe_load(open("config/models.yaml"))

_detector = build_detector({"detector": _models["detector"], **_cfg})
_captioner = build_captioner({"captioner": _models["captioner"]})


@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    dets = _detector(img)
    scene = _captioner.caption_from_bgr(img, max_new_tokens=_cfg["caption"]["max_new_tokens"])
    return {"scene_caption": scene, "detections": dets}


if __name__ == "__main__":
    uvicorn.run(app, host=_cfg["server"]["host"], port=_cfg["server"]["port"])
