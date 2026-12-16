"""Reference rule: the last price-like mention with an offer cue."""
import json
import re

from data import read_split, report

PRICE = re.compile(
    r"(?<!\d)\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)*"
    r"(?:[ \u00a0]*(?:миллион(?:а|ов)?|млн|тысяч[аи]?|тыс|тр|т|к|k)\b)?"
    r"(?:[ \u00a0]*(?:₽|руб(?:лей|ля|ль)?\b|р\b))?",
    re.IGNORECASE,
)
OFFER = re.compile(
    r"\b(?:за|до|дам|даю|готов[аы]?|могу|можно|бюджет|максимум|"
    r"забер\w*|возьм\w*|куплю|отда\w*|уступ\w*|предлага\w*|рассмотр\w*)\b",
    re.IGNORECASE,
)


def candidates(payload):
    for message in json.loads(payload):
        if message["side"]:
            continue
        text = message["text"]
        for match in PRICE.finditer(text):
            context = text[:match.start()] + text[match.end():]
            if OFFER.search(context) or not context.strip(" ?!.₽\n"):
                yield match.group()


if __name__ == "__main__":
    rows = read_split("val")
    predictions = [next(reversed(list(candidates(r["payload"]))), "NONE") for r in rows]
    report(rows, predictions, "Rules")
