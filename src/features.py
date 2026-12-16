"""Generate buyer spans, numerical features and marked text contexts."""
import json
import re

from data import VERTICALS

NUMBER = r"\d+(?:[ ’'\xa0\u202f]\d{3})*(?:[.,]\d+)*"
SCALE = r"(?:миллион(?:а|ов)?|милл?|млн?|лям(?:а|ов)?|м|тысяч[аиу]?|тыщ[аи]?|тыс|тр|т|к|k)"
CURRENCY = r"(?:руб(?:лей|ля|ль)?\b|р\b|₽|\$|рэ\b)"
WORDS = (r"миллион(?:а|ов)?|лям|десятку|полмиллиона|тысяча|тысячи|сотку|полтинник|тысячу|полтора|сто|двести|триста|четыреста|"
         r"пятьсот|шестьсот|семьсот|восемьсот|девятьсот|двадцать|тридцать|сорок|пятьдесят|"
         r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|шестьдесят|семьдесят|восемьдесят|девяносто|один|два|три|четыре|пять|шесть|семь|восемь|девять|десять")
SPAN = re.compile(
    rf"{NUMBER}[ ]*(?:миллион(?:а|ов)?|млн|мил|лям|м)\.?[ ]+\d{{1,3}}(?:[ ]*(?:тыс|т|тысяч)\b)?"
    rf"|{NUMBER}(?:[ \xa0]*\.?{SCALE}\b)?(?:\.?[ \xa0]*{CURRENCY})?(?:/мес\b| в месяц\b)?"
    rf"|\b(?:{WORDS})(?: +(?:{WORDS}|тысяч[аи]?|рублей))*\b", re.I)
MASK = re.compile(r"<[^>]*>|\\u[0-9A-Fa-f]{4}")
CUES = [re.compile(pattern) for pattern in (
    r"\bза\b", r"\bпо\b", r"\bдо\b", r"\bот\b", r"бюджет|максим|потолок|предел|рассчитыва",
    r"заб[еи]р|возьм|взя[лт]|куп[ил]|покуп|выкуп", r"отда|отд[ае]те|продад|уступ|отпуст|сдад",
    r"предл[ао]|готов|могу|дам\b|даю\b|дава[йт]|дал бы", r"торг|цена|цене|цену|стоим|дорого",
    r"доплат|обмен|меняю|меняете", r"скид|скин|сброс|подвин|дешевле|сниз|минус",
    r"достав|пересыл|привез|отправ|авито", r"налич|сегодня|сразу|приед|сейчас|срочно",
    r"если|возмож|можно|соглас|устро|интерес|вариант|рассмотр|получится|реально",
    r"сколько|почем|подскаж|какая|какой|свобод|брон|стоит", r"дней|сут|день|час|месяц|ноче|недел",
    r"челов|взрос|дет|гост|спаль|мест|кв\.?|метр|размер|штук|комнат|год[ау]?\b",
    r"ноябр|декабр|январ|феврал|марта|апрел|мая|июн|июл|август|сентябр|октябр|числа",
    r"нет\b|мало|отказ|спасибо|не готов|без торга|крайн|миним|смешно|предлагали",
    r"других|магазин|новый|брали|брал|покупал|продают|видел|нашел|объявлен",
    r"не готов|не смогу|не буду|не могу|дорог|не возьму|не потян|не куплю|ошиб|не дам|не за|не хочу",
    r"приобр|беру|забрать|взял|возьму|готов|предлож|покупаю|купить|хочу|дам|взяла|отдать",
    r"на рук|имею|есть|располага|наш[её]л|собра|потяну|в районе|ориентир|всего|дума[лю]|планир|ищу",
    r"подумай|надума|звонит|пишите|предложение|решите|рассмотрите|предлога|окончательн|край|устроит",
    r"сверху|добав|доплат|сброс|уступите|скинуть|скинете|торга|торгом|скидк|дешевле",
    r"соток|сотк|квадрат|человек|года|лет|шт\b|тыс[. ]*км|пробег|размер|платеж|залог|комисси|процент",
    r"уже|стои[лт]|продал|покупал|наш[её]л|обош|предлагал|объявлен|друг|цены|сай[т]|написан",
    r"да\b|хорошо|ладно|давайте|договор|соглас|приед|завтра|приезжа|забира|берите|продам|отдам",
    r"нет\b|мало|не интерес|не отдам|отказ|извините|предлож|не готов|без торга|миним|низк|спасибо",
)]


def normalize(text):
    return re.sub(r"\s+", " ", MASK.sub(" ", text.lower().replace("ё", "е"))).strip()


def spans(text):
    masked = MASK.sub(lambda m: "|" * len(m[0]), text)
    for match in SPAN.finditer(masked):
        start, end = match.span()
        yield start, end
        monthly = re.search(r"(?:/мес| в месяц)$", text[start:end], re.I)
        if monthly:
            yield start, start + monthly.start()
        if text[end:end+1] == "." and text[end-1].isalpha():
            yield start, end + 1


def amount(raw):
    compact = re.sub(r"[\s’']+", "", raw.lower())
    match = re.match(r"\d+(?:[.,]\d+)*", compact)
    if not match:
        return 0
    parts = re.split("[.,]", match[0])
    value = float("".join(parts)[:12])
    if len(parts) == 2 and len(parts[1]) < 3:
        value /= 10 ** len(parts[1])
    suffix = compact[match.end():].strip(".")
    if suffix.startswith(("м", "лям")):
        value *= 1_000_000
        tail = re.search(r"\d+", suffix)
        if tail:
            value += int(tail[0]) * 1000
    if suffix.startswith(("т", "к", "k")):
        value *= 1000
    return value


def describe(row):
    messages = json.loads(row["payload"])
    normalized = [normalize(m["text"]) for m in messages]
    found = []
    for i, msg in enumerate(messages):
        if not msg["side"]:
            for a, b in spans(msg["text"]):
                raw = msg["text"][a:b]
                found.append((i, a, b, raw, amount(raw)))
    seller_values = [[amount(m[0]) for m in SPAN.finditer(s)] if messages[i]["side"] else []
                     for i, s in enumerate(normalized)]
    maximum = max((entry[-1] for entry in found), default=0)
    for j, (i, a, b, raw, value) in enumerate(found):
        text = messages[i]["text"]
        left, right = normalize(text[:a]), normalize(text[b:])
        prev = normalized[i-1] if i else ""
        after = normalized[i+1] if i+1 < len(messages) else ""
        seller = next((normalized[k] for k in range(i+1, len(messages)) if messages[k]["side"]), "")
        digits = re.sub(r"\D", "", raw)
        form = re.sub(r"\d+", "#", normalize(raw))
        marked = left[-85:] + " @ " + right[:85]
        context = re.sub(r"\d+", "#", marked)
        short = re.sub(r"\d+", "#", left[-24:] + " @ " + right[:24])
        model_text = f"{row['vertical']} {form} {short} | {context} | {seller[:65]}"
        features = [
            *[row["vertical"] == v for v in VERTICALS],
            len(messages), i, len(messages)-i, len(found), j, len(found)-j,
            len(left), len(right), len(text), len(raw), len(digits), len(digits)-len(digits.rstrip("0")),
            value, value == maximum, value / max(1, maximum), 1900 <= value <= 2035,
            raw.endswith("."), "?" in text, right.startswith("?"), left.endswith("за"),
            bool(re.search(r"[%:/+-]$", left)), bool(re.match(r"[%:/+-]", right)),
            bool(re.match(r"(?:год|лет|шт|чел|км|см|мм|час|дн|сут|м2|сек|мин|кг|мест|шт|взр)", right)),
            bool(re.search(r"[а-яa-z]$", text[:a].lower())), text[b:b+1].isalpha(),
            *[s in form for s in ("₽", "р", "ты", "т", "к", "м", ".", ",", " ")],
            len(prev), len(after), len(seller), i > 0 and messages[i-1]["side"],
            after == seller, raw in prev, raw in seller, "?" in seller,
            len(re.findall(r"\d+", seller)), len(re.findall(r"\d+", marked)),
        ]
        prior = [v for values in seller_values[:i] for v in values if v > 0]
        future = [v for values in seller_values[i+1:] for v in values if v > 0]
        same = [entry for entry in found if entry[0] == i]
        features.extend([
            len(same), len(set(item[3] for item in found)),
            sum(item[-1] > value for item in found), sum(item[-1] == value for item in found),
            i == found[-1][0], i == found[0][0], a == same[0][1], b == same[-1][2],
            value % 10 == 0, value % 50 == 0, value % 100 == 0, 0 < value < 32,
            left.endswith(("до", "-", "–", "—")), right.startswith(("-", "–", "—", "до ")),
            bool(re.search(r"\d\s*[-–—]$", left)), bool(re.match(r"[-–—]\s*\d", right)),
            bool(re.search(r"\b(за|до|по|дам|есть|даю|бюджет|максимум|могу|только|около)$", left)),
            bool(re.search(r"\b(на|от|с|отдам|скидка|доплата|скинете|уже|стоит)$", left)),
            bool(re.match(r"не (готов|могу|буду|возьму|куплю|интерес|хочу|потяну)", right)),
            bool(re.match(r"(заб|беру|мож|возьм|отда|нал|дам|готов|куп|предл|устро|реал|прода)", right)),
            bool(re.match(r"(есть|всего|на рук|потяну|максимум|устро|край|предлаг)", right)),
            bool(re.search(r"(?:забрать|возьму|куплю|приеду|заберу) за$", left)),
            bool(re.search(r"(?:минус|скидк\w*|уступ\w*|допла\w*|достав\w*)$", left)),
            bool(re.match(r"(?:скин|скид|уступ|доплат|достав|сверху|входит|км|соток)", right)),
            bool(re.match(r"^(?:здравствуйте|привет|добрый день|добрый вечер|доброе утро)?[.,! ]*$", left)),
            not right.strip("?!., "), "нет" in seller[:20], "не" in right[:5],
            len(prior), len(future), value in prior, value in future,
            min((abs(v-value)/max(value, 1) for v in prior), default=-1),
            min((abs(v-value)/max(value, 1) for v in future), default=-1),
            value / max(1, prior[-1]) if prior else -1,
            value / max(1, future[0]) if future else -1,
        ])
        for area in (left[-24:], right[:24], marked, prev[:100], after[:100], seller[:150]):
            features.extend(bool(cue.search(area)) for cue in CUES)
        # Keep words from different speakers in distinct vocabularies.
        fields = {"before": left[-80:], "after": right[:80], "reply": seller[:180],
                  "prior": prev[-120:], "next": after[:120]}
        tokens = []
        for role, field in fields.items():
            words = re.findall(r"[а-яa-z]+|[?!]|\d+", re.sub(r"\d+", "0", field))
            stems = [word[:5] for word in words]
            tokens.extend(role + "_" + word for word in stems)
            if stems:
                closest = stems[-1] if role in ("before", "prior") else stems[0]
                tokens.append("near_" + role + "_" + closest)
        tokens.extend([row["vertical"], "format_" + form.replace(" ", "_"),
                       "length_" + str(len(digits)), "zero_" + str(len(digits)-len(digits.rstrip("0")))])
        features.extend([
            "месяц" in raw.lower(), "/мес" in raw.lower(),
            right.startswith(("в месяц", "/мес")), bool(re.search(r"\d[.,]\d", raw)),
            len(raw) > 1 and raw[-1].isalpha(), left.endswith("не"),
            len([v for v in future if v > value]), len([v for v in prior if v > value]),
            any(v > value and v < 2 * value for v in future),
            any(v > value and v < 2 * value for v in prior),
            "?" in prev, "?" in after, "?" in left, "?" in right[:5],
            len(left.split()), len(right.split()), len(seller.split()),
            bool(re.search(r"^(\W|здравствуйте|добрый|вечер|день|утро|привет|за)*$", left)),
        ])
        yield raw, model_text, features, " ".join(tokens)
