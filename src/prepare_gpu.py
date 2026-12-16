"""Build candidate contexts without chat IDs for private GPU runs."""
import json
import re
from pathlib import Path

from data import read_split, clean, VERTICALS
from features import spans, MASK


def datasets():
    val = read_split("val")
    held = {r["payload"] for r in val}
    train = clean([r for r in read_split("train") if r["payload"] not in held])
    return train, val, read_split("test")


def shorten(s):
    s = MASK.sub(" ", s)
    s = re.sub(r"https?://\S+|\S+@\S+\.\S+|(?:\+?7|8)(?:[ ()-]*\d){10}\b", " ... ", s)
    return " ".join(s.split())


def mentions(row):
    messages = json.loads(row["payload"])
    turns = [("Продавец: " if m["side"] else "Покупатель: ") + shorten(m["text"]) for m in messages]
    for i, m in enumerate(messages):
        if m["side"]:
            continue
        text = m["text"]
        for a, b in spans(text):
            raw = text[a:b]
            # Keep the exact answer locally. Only the representations used by the model travel.
            left = shorten(text[:a])[-220:]
            right = shorten(text[b:])[:220]
            previous = " | ".join(turns[max(0, i-3):i])[-240:]
            following = " | ".join(turns[i+1:i+5])[:320]
            yield raw, [previous, left, shorten(raw), right, following]


def build():
    dataset = []
    for rows in datasets():
        examples = []
        for row in rows:
            labels = []
            contexts = []
            for raw, context in mentions(row):
                labels.append(int(raw == row.get("target")))
                contexts.append(context)
            examples.append([VERTICALS.index(row["vertical"]), int(row.get("target", "NONE") != "NONE"),
                             labels, contexts])
        print(len(examples), sum(len(r[2]) for r in examples), sum(any(r[2]) for r in examples))
        dataset.append(examples)
    Path("work").mkdir(exist_ok=True)
    Path("work/price_contexts.json").write_text(json.dumps(dataset, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    build()
