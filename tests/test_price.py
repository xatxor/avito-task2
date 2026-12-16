import csv
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import clean, export
from postprocess import adjust
from predict import choose, index_rows, THRESHOLDS


def chat(text, seller="", target="NONE"):
    messages = [{"text": seller, "side": True}, {"text": text, "side": False}]
    return {"chat_id": "007", "vertical": "Goods", "target": target,
            "payload": json.dumps(messages, ensure_ascii=False)}


class PriceTests(unittest.TestCase):
    def test_buyer_only(self):
        _, values = index_rows([chat("Могу дать 12,5к", "Цена 15000")])
        self.assertEqual(values, ["12,5к"])

    def test_no_amount(self):
        rows = [chat("Дорого", "Отдам за 500")]
        self.assertEqual(choose(rows, index_rows(rows), [], THRESHOLDS), ["NONE"])

    def test_threshold(self):
        rows = [chat("За 1000 заберу")]
        idx = index_rows(rows)
        self.assertEqual(choose(rows, idx, [.39], THRESHOLDS), ["NONE"])
        self.assertEqual(choose(rows, idx, [.40], THRESHOLDS), ["1000"])

    def test_direction(self):
        rows = [chat("Свой телефон отдам за 15000")]
        scores, _ = adjust(rows, np.array([.9]))
        self.assertEqual(scores.tolist(), [0.])

    def test_duplicates(self):
        a = chat("Бюджет 1000", target="1000")
        self.assertEqual(clean([a, a.copy()]), [a])
        self.assertEqual(clean([a, dict(a, target="NONE")]), [])

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            export([chat("Дам 12,5к")], ["12,5к"])
            with open("answer.csv", newline="", encoding="utf8") as f:
                self.assertEqual(list(csv.reader(f)), [["chat_id", "target_price"], ["007", "12,5к"]])


if __name__ == "__main__":
    unittest.main()
