from ultralytics import YOLO


class YOLOv8Detector:
    def __init__(self, weights="yolov8n.pt", conf=0.4, iou=0.5, imgsz=640):
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz

    def __call__(self, bgr):
        results = self.model.predict(
            bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False
        )
        out = []
        r = results[0]
        names = r.names
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            cls_id = int(box.cls)
            conf = float(box.conf)
            label = names[cls_id]
            out.append({"box": xyxy, "label": label, "score": conf})
        return out
