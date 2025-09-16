import time
import threading
import cv2, yaml, uvicorn
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from src.pipeline import build_detector, build_captioner, build_vqa
from src.visualize import draw_box_label


app = FastAPI()
_cfg = yaml.safe_load(open("config/default.yaml"))
_models = yaml.safe_load(open("config/models.yaml"))

_detector = build_detector({"detector": _models["detector"], **_cfg})
_captioner = build_captioner({"captioner": _models["captioner"]})
_vqa = build_vqa({"vqa": _models["vqa"]})


class _Camera:
    def __init__(self, source: str, webcam_index: int = 0):
        if source == "webcam":
            self.cap = cv2.VideoCapture(webcam_index)
        else:
            self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest = frame
            # Throttle if video source is too fast
            time.sleep(0.001)

    def get_latest(self):
        with self.lock:
            if self.latest is None:
                return None
            return self.latest.copy()

    def release(self):
        self.running = False
        try:
            self.t.join(timeout=0.5)
        except Exception:
            pass
        self.cap.release()


_cam = _Camera(_cfg.get("source", "webcam"), _cfg.get("webcam_index", 0))


@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    dets = _detector(img)
    scene = _captioner.caption_from_bgr(img, max_new_tokens=_cfg["caption"]["max_new_tokens"])
    return {"scene_caption": scene, "detections": dets}


def _mjpeg_stream():
    last_dets = []
    i = 0
    while True:
        frame = _cam.get_latest()
        if frame is None:
            time.sleep(0.01)
            continue
        # Update detections every 5 frames to reduce load
        if i % 5 == 0:
            try:
                last_dets = _detector(frame)
            except Exception:
                last_dets = []
        canvas = frame.copy()
        for d in last_dets:
            canvas = draw_box_label(canvas, d["box"], d["label"], d["score"])
        ok, buf = cv2.imencode('.jpg', canvas)
        if not ok:
            continue
        jpg = buf.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        i += 1
        time.sleep(0.03)  # ~30-33 FPS cap


@app.get("/video")
def video():
    return StreamingResponse(_mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame")


class ChatRequest(BaseModel):
    question: str
    max_new_tokens: int | None = 128
    temperature: float | None = 0.8
    top_p: float | None = 0.9
    top_k: int | None = 50
    repetition_penalty: float | None = 1.1
    do_sample: bool | None = True


@app.post("/chat")
async def chat(req: ChatRequest):
    frame = _cam.get_latest()
    if frame is None:
        return {"answer": "No frame available yet. Please try again in a moment."}
    ans = _vqa.answer_from_bgr(
        frame,
        req.question,
        max_new_tokens=req.max_new_tokens or 128,
        temperature=req.temperature if req.temperature is not None else 0.8,
        top_p=req.top_p if req.top_p is not None else 0.9,
        top_k=req.top_k if req.top_k is not None else 50,
        repetition_penalty=req.repetition_penalty if req.repetition_penalty is not None else 1.1,
        do_sample=req.do_sample if req.do_sample is not None else True,
    )
    return {"answer": ans}


app.mount("/", StaticFiles(directory="src/server/web", html=True), name="web")


@app.on_event("shutdown")
def _shutdown():
    try:
        _cam.release()
    except Exception:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host=_cfg["server"]["host"], port=_cfg["server"]["port"])
