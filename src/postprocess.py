"""Adjust textual boundaries and interpret offers in the buyer's own words."""
import json
import re

from prepare_gpu import mentions


SELLING = re.compile(r"\b(?:отдам|продам|отдаю|продаю|продаём|продаем) за$")
CORRECTION = re.compile(r"\b(?:ошибся|ошиблась|опечатка|имел в виду|имела в виду)\b.{0,20}$")
THOUSANDS = re.compile(r"\bтысяч(?: за)?$", re.I)
BUDGET = re.compile(r"бюджет|рассчитыва|максимум|улож")
ESTIMATE = re.compile(r"\b(?:думал\w*|рассчитыва\w*|планир\w*)\b.{0,22}$")
QUESTION = re.compile(
    r"готовы заплатить|на какую сумму|ваш бюджет|какой бюджет|сколько дадите|по цене рассчитываете"
)


def refine(rows, probs):
    scores = probs.copy()
    fragments = []
    for row in rows:
        for raw, (previous, left, _, right, _) in mentions(row):
            i = len(fragments)
            fragment = raw
            before = left.lower()
            if SELLING.search(before):
                scores[i] = 0
            if CORRECTION.search(before) and len(raw) >= 2 and scores[i] > 0.05:
                scores[i] = 1
            prefix = THOUSANDS.search(left)
            if prefix and raw.isdigit() and len(raw) <= 3:
                proposed = prefix[0] + " " + raw
                # Normalization can collapse whitespace. Only copy a literal source span.
                messages = json.loads(row["payload"])
                if any(proposed in m["text"] and not m["side"] for m in messages):
                    fragment = proposed
                    if BUDGET.search((previous + left + right).lower()):
                        scores[i] = max(scores[i], 0.75)
            if ESTIMATE.search(before) and scores[i] > 0.10:
                scores[i] = max(scores[i], 0.5)
            if QUESTION.search(previous.lower()[-100:]) and scores[i] > 0.20:
                scores[i] = max(scores[i], 0.5)
            fragments.append(fragment)
    return scores, fragments


MONTH = re.compile(r"(?:/мес(?:яц)?|в месяц)$", re.I)
ADD = re.compile(r"(\d+(?:[.,]\d+)?\s*\+\s*)$")
BUYBACK = re.compile(r"выкупим|за сколько продадите|пришлите фото дефектов|рассмотрите продажу")
IMPERATIVE = re.compile(r"^купите\b")


def adjust(rows, probabilities):
    scores, fragments = refine(rows, probabilities)
    i = 0
    for row in rows:
        candidates = list(mentions(row))
        amounts = {raw for raw, _ in candidates}
        for raw, (previous, left, _, right, after) in candidates:
            if row["vertical"] == "Services":
                context = (previous[-115:] + " " + after[:105]).lower()
                refusal = "сколько хотите" in context and "откажусь" in after.lower()
                counter = "могу предложить" in previous.lower() and right.lower().startswith("стоит ")
                selling = not left and not right and (BUYBACK.search(context) or refusal)
                if selling or counter or IMPERATIVE.search(right.lower()):
                    scores[i] = 0
            if row["vertical"] == "Realty":
                if MONTH.search(raw) and scores[i] > .25 and re.search(r"\bза$", left, re.I):
                    scores[i] = max(scores[i], .75)
                if re.search(r"могу дать|готов купить|готова купить", right[:22], re.I) and scores[i] > .12:
                    scores[i] = max(scores[i], .70)
            proposed = None
            prefix = ADD.search(left)
            if prefix and row["vertical"] == "Realty" and len(raw) >= 5:
                proposed = prefix[1] + " " + raw
            if raw[-1].isdigit() and raw + "₽" in amounts:
                proposed = raw + "₽"
            if proposed and any(proposed in m["text"] and not m["side"] for m in json.loads(row["payload"])):
                fragments[i] = proposed
            i += 1
    assert i == len(scores)
    return scores, fragments
