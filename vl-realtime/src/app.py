import argparse
from src.pipeline import run_realtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--models", default="config/models.yaml")
    parser.add_argument("--detector-backend", choices=["yolo_v8", "qwen_vl"], help="Override detector backend")
    parser.add_argument("--captioner-backend", choices=["blip"], help="Override captioner backend")
    parser.add_argument("--vqa-backend", choices=["blip_vqa", "qwenvl"], help="Override VQA backend")
    parser.add_argument("--segmenter-backend", choices=["sam2", "sam_v1", "none"], help="Override segmenter backend or disable")
    args = parser.parse_args()
    overrides = {}
    if args.detector_backend:
        overrides["detector"] = args.detector_backend
    if args.captioner_backend:
        overrides["captioner"] = args.captioner_backend
    if args.vqa_backend:
        overrides["vqa"] = args.vqa_backend
    if args.segmenter_backend:
        overrides["segmenter"] = args.segmenter_backend
    run_realtime(args.config, args.models, overrides or None)
