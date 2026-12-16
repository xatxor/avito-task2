"""Train the four sets of models used for the final submission."""
import argparse
import gc
from pathlib import Path

import torch

from gpu_train import run
from joint import train_joint


def train(stage):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU training")
    if not Path("/kaggle/working").exists():
        Path("work/predictions").mkdir(exist_ok=True, parents=True)
    if stage == "individual":
        run("roberta", seed=42)
    elif stage == "joint":
        train_joint("roberta", seed=21)
    else:
        for fold in range(5):
            if stage == "individual_cv":
                run("roberta", seed=97+fold, batch_size=16, fold=fold)
            elif stage == "joint_cv":
                train_joint("roberta", seed=97+fold, fold=fold)
            else:
                raise ValueError(stage)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = ["individual", "joint", "individual_cv", "joint_cv"]
    parser.add_argument("--stage", choices=stages)
    args = parser.parse_args()
    for stage in [args.stage] if args.stage else stages:
        train(stage)
        gc.collect()
        torch.cuda.empty_cache()
