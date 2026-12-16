"""Create standalone Kaggle notebooks from the training sources in this directory."""
import json
from pathlib import Path

DIRECTORY = Path("work/notebooks")
HEADER = """assert torch.cuda.is_available(), "Enable a GPU accelerator"
import transformers
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())
"""


def write(name, source, tasks):
    runner = HEADER + "\n".join(task + "\ngc.collect()\ntorch.cuda.empty_cache()" for task in tasks)
    cells = [{"cell_type": "code", "id": f"cell{i}", "metadata": {}, "execution_count": None,
              "outputs": [], "source": block.splitlines(keepends=True)}
             for i, block in enumerate((source, runner))]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}}}
    path = DIRECTORY / f"{name}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent
    encoder = (src / "gpu_train.py").read_text(encoding="utf8")
    joint = (src / "joint.py").read_text(encoding="utf8")
    runner = (src / "train_gpu.py").read_text(encoding="utf8")
    source = encoder + "\n" + joint[joint.index("def pack("):] + "\n" + runner[runner.index("def train("):runner.index("if __name__")]
    for name in ("individual", "joint", "individual_cv", "joint_cv"):
        write(name, source, [f"train('{name}')"])
