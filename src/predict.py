"""Aggregate aligned predictions and write the final CSV."""
from pathlib import Path

import numpy as np

from data import VERTICALS, export, report
from postprocess import adjust
from prepare_gpu import datasets, mentions

PREDICTIONS = Path("work/predictions")
THRESHOLDS = {"Goods": .40, "Transport": .45, "Realty": .35, "Services": .30}


def index_rows(rows):
    owners, raw = [], []
    for i, row in enumerate(rows):
        for fragment, _ in mentions(row):
            owners.append(i)
            raw.append(fragment)
    return np.asarray(owners), raw


def choose(rows, index, values, thresholds):
    owners, raw = index
    confidence = np.full(len(rows), -1.0)
    output = ["NONE"] * len(rows)
    for i, price, p in zip(owners, raw, values, strict=True):
        if p > confidence[i] and p >= thresholds[rows[i]["vertical"]]:
            confidence[i], output[i] = p, price
    return output


def aligned_folds(folder, model, epoch, indices):
    train, val, test = indices
    owners = train[0]
    oof = np.zeros(len(owners), dtype=np.float64)
    written = np.zeros(len(owners), dtype=bool)
    assigned = set()
    external, benchmark = [], []
    for fold in range(5):
        path = folder / f"{model}_{97+fold}_fold{fold}_e{epoch}.npz"
        with np.load(path) as data:
            held = data["held"]
            assert not assigned.intersection(held)
            assigned.update(held)
            selected = np.isin(owners, held)
            assert np.array_equal(owners[selected], held[data["val_owner"]])
            assert np.array_equal(val[0], data["external_owner"])
            assert np.array_equal(test[0], data["test_owner"])
            assert not written[selected].any()
            written[selected] = True
            oof[selected] = data["val"]
            external.append(data["external"])
            benchmark.append(data["test"])
    assert written.all()
    return np.array(oof), np.mean(external, axis=0), np.mean(benchmark, axis=0)


def checkpoint_average(prefix, split, owners):
    predictions = []
    for epoch in (2, 3):
        path = Path(PREDICTIONS, f"{prefix}_e{epoch}.npz")
        with np.load(path) as file:
            if not np.array_equal(file[split + "_owner"], owners):
                raise ValueError(f"Candidate order mismatch in {path}")
            probabilities = file[split]
            if not ((0 <= probabilities) & (probabilities <= 1)).all():
                raise ValueError(f"Invalid probabilities in {path}")
            predictions.append(probabilities)
    return np.mean(predictions, axis=0)


def combine(split, index):
    cpu = np.load(f"work/cpu_{split}.npy")
    individual = checkpoint_average("roberta_42", split, index[0])
    joint = checkpoint_average("joint_roberta_21", split, index[0])
    return 0.50 * joint + 0.30 * individual + 0.20 * cpu


def family(name, indices):
    epochs = [aligned_folds(PREDICTIONS, name, epoch, indices) for epoch in (2, 3)]
    return [np.average(group, axis=0, weights=[1, 1]) for group in zip(*epochs, strict=True)]


def main():
    parts = datasets()
    indices = [index_rows(rows) for rows in parts]
    joint = family("joint_roberta", indices)
    individual = family("roberta", indices)
    print(*VERTICALS, "Macro-F1")
    for i, rows in enumerate(parts):
        owners, _ = indices[i]
        split = ["oof", "val", "test"][i]
        cpu = np.load(f"work/cpu_{split}.npy")
        scores = .5 * joint[i] + .3 * individual[i] + .2 * cpu
        if i:
            transport = np.array([rows[k]["vertical"] == "Transport" for k in owners])
            scores = np.where(transport, scores, combine(split, indices[i]))
        scores, fragments = adjust(rows, scores)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite scores in {split}")
        predictions = choose(rows, (owners, fragments), scores, THRESHOLDS)
        if split == "test":
            export(rows, predictions)
        else:
            print(report(rows, predictions, split))


if __name__ == "__main__":
    main()
