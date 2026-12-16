"""CSV loading, consistency checks and the official exact-match metric."""
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_split(split):
    name = split + ".csv"
    if Path(name).exists():
        with open(name, encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    with ZipFile("Данные_для_кандидатов.zip") as archive:
        with archive.open(name) as stream:
            return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))


def clean(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["payload"]].append(row)
    return [group[0] for group in groups.values()
            if len({(r["target"], r["vertical"]) for r in group}) == 1]


def report(rows, predictions, label):
    counts = {v: Counter() for v in VERTICALS}
    for row, pred in zip(rows, predictions, strict=True):
        group = counts[row["vertical"]]
        group["P"] += pred != "NONE"
        group["T"] += row["target"] != "NONE"
        group["C"] += pred != "NONE" and pred == row["target"]
    scores = [2 * c["C"] / (c["P"] + c["T"]) for c in counts.values()]
    print(label, *(f"{x:.5f}" for x in [*scores, sum(scores) / 4]), flush=True)
    return counts


def export(rows, predictions):
    ids = [r["chat_id"] for r in rows]
    assert len(ids) == len(set(ids)) and all(ids)
    pairs = list(zip(ids, predictions, strict=True))
    for row, (_, value) in zip(rows, pairs, strict=True):
        assert value.strip() and value == value.strip()
        assert value == "NONE" or any(value in m["text"] for m in json.loads(row["payload"]) if not m["side"])
    path = Path("answer.tmp")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(pairs)
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        assert next(reader) == ["chat_id", "target_price"]
        assert list(map(tuple, reader)) == pairs
    path.replace("answer.csv")
    print("Verified rows:", len(pairs))


if __name__ == "__main__":
    known_ids, known_chats = set(), set()
    for split in ("train", "val", "test"):
        rows = read_split(split)
        ids = {r["chat_id"] for r in rows}
        chats = {r["payload"] for r in rows}
        assert not ids & known_ids
        print(split, len(rows), "unique ids", len(ids), "shared payloads", len(chats & known_chats))
        known_ids.update(ids)
        known_chats.update(chats)
        for vertical in VERTICALS:
            subset = [r for r in rows if r["vertical"] == vertical]
            print(vertical, len(subset), end=" ")
            if split == "test":
                print()
                continue
            positives = [r for r in subset if r["target"] != "NONE"]
            absent = sum(not any(r["target"] in m["text"] for m in json.loads(r["payload"])
                                 if not m["side"]) for r in positives)
            print("prices", len(positives), "missing from buyer", absent)
