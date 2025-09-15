import cv2


def open_source(source, webcam_index=0):
    if source == "webcam":
        cap = cv2.VideoCapture(webcam_index)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    return frame
