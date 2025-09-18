import argparse
from src.pipeline import run_realtime


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--models", default="config/models.yaml")
    args = parser.parse_args()
    run_realtime(args.config, args.models)
