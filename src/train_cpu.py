"""Train on complete dialogues, tune decisions on train OOF, score on val."""
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from data import VERTICALS, clean, read_split, report
from features import describe


# Character LR, CatBoost, joint LR, ExtraTrees, speaker-aware LR.
WEIGHTS = [0.1, 0.45, 0.1, 0.1, 0.25]
# Frozen train OOF thresholds for the final refit.
CUTOFFS = {"Goods": 0.405, "Transport": 0.435, "Realty": 0.332, "Services": 0.218}


class Candidates:
    def __init__(self, rows):
        self.rows = rows
        owners, strings, texts, features, labels = [], [], [], [], []
        tokens = []
        for i, row in enumerate(rows):
            for raw, text, numeric, words in describe(row):
                tokens.append(words)
                owners.append(i)
                strings.append(raw)
                texts.append(text)
                features.append(numeric)
                labels.append(raw == row.get("target"))
        self.owner = np.array(owners)
        self.raw = np.array(strings, dtype=object)
        self.tokens = np.array(tokens, dtype=object)
        self.text = np.array(texts, dtype=object)
        self.x = np.asarray(features, dtype=np.float32)
        self.y = np.array(labels, dtype=int)
        print("Dialogs, candidates, covered:", len(rows), len(labels), len(set(self.owner[self.y == 1])))

    def best(self, probabilities):
        score = np.zeros(len(self.rows))
        prediction = np.full(len(self.rows), "NONE", dtype=object)
        for i, raw, p in zip(self.owner, self.raw, probabilities, strict=True):
            if p > score[i]:
                score[i] = p
                prediction[i] = raw
        return score, prediction


def train_fold(train, fit, other, predict, seed):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4,
                                 sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(train.text[fit])
    linear = LogisticRegression(C=12, max_iter=300, solver="liblinear", random_state=seed)
    linear.fit(matrix, train.y[fit])
    text_pred = vectorizer.transform(other.text[predict])
    text_prob = linear.predict_proba(text_pred)[:, 1]

    def combine(text_matrix, features):
        binary = (features > 0).astype(np.float32)
        return hstack([text_matrix, csr_matrix(binary * 0.16)], format="csr")

    joint = LogisticRegression(C=7, max_iter=300, solver="liblinear", random_state=seed)
    joint.fit(combine(matrix, train.x[fit]), train.y[fit])
    joint_prob = joint.predict_proba(combine(text_pred, other.x[predict]))[:, 1]
    forest = ExtraTreesClassifier(n_estimators=220, min_samples_leaf=2, n_jobs=6, random_state=seed)
    forest.fit(train.x[fit], train.y[fit])
    forest_prob = forest.predict_proba(other.x[predict])[:, 1]
    words = TfidfVectorizer(analyzer=str.split, min_df=3, dtype=np.float32)
    words_fit = words.fit_transform(train.tokens[fit])
    words_pred = words.transform(other.tokens[predict])
    lexical = LogisticRegression(C=8, max_iter=300, solver="liblinear", random_state=seed)
    lexical.fit(hstack([words_fit, matrix * 0.65]), train.y[fit])
    lexical_prob = lexical.predict_proba(hstack([words_pred, text_pred * 0.65]))[:, 1]
    tree = CatBoostClassifier(depth=6, iterations=440, learning_rate=0.08, l2_leaf_reg=3,
                              random_seed=seed, thread_count=8, verbose=False, allow_writing_files=False)
    tree.fit(train.x[fit], train.y[fit])
    tree_prob = tree.predict_proba(other.x[predict])[:, 1]
    return np.column_stack([text_prob, tree_prob, joint_prob, forest_prob, lexical_prob])


def cross_validate(train):
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train.rows]
    oof = np.zeros((len(train.y), 5))
    for k, (_, held) in enumerate(folds.split(strata, strata)):
        mask = np.isin(train.owner, held)
        oof[mask] = train_fold(train, ~mask, train, mask, 42+k)
        print("Fold", k+1, flush=True)
    return oof


def decide(data, prob, cutoffs):
    scores, best = data.best(prob)
    return [raw if score >= cutoffs[row["vertical"]] else "NONE"
            for score, raw, row in zip(scores, best, data.rows, strict=True)]


def validation_data():
    val_rows = read_split("val")
    held = {r["payload"] for r in val_rows}
    train_rows = clean([r for r in read_split("train") if r["payload"] not in held])
    return Candidates(train_rows), Candidates(val_rows)



def main():
    cache = Path("work")
    cache.mkdir(exist_ok=True)
    train, val = validation_data()
    oof = cross_validate(train) @ WEIGHTS
    scores = train_fold(train, slice(None), val, slice(None), 42) @ WEIGHTS
    np.save(cache / "cpu_oof.npy", oof)
    np.save(cache / "cpu_val.npy", scores)
    print(*VERTICALS, "Macro-F1")
    report(train.rows, decide(train, oof, CUTOFFS), "CPU OOF")
    report(val.rows, decide(val, scores, CUTOFFS), "CPU val")
    del train, val

    full = Candidates(clean(read_split("train") + read_split("val")))
    test = Candidates(read_split("test"))
    scores = train_fold(full, slice(None), test, slice(None), 42) @ WEIGHTS
    np.save(cache / "cpu_test.npy", scores)


if __name__ == "__main__":
    main()
