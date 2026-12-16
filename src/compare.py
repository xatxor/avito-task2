"""Compare validation scores from cached predictions without fitting models."""
import numpy as np

from baseline import candidates
from data import VERTICALS, report
from postprocess import adjust, refine
from predict import THRESHOLDS, checkpoint_average, choose, combine, family, index_rows
from prepare_gpu import datasets


def main():
    parts = datasets()
    indices = [index_rows(rows) for rows in parts]
    rows = parts[1]
    owners, raw = indices[1]
    common = dict.fromkeys(VERTICALS, .40)
    first = dict(THRESHOLDS, Realty=.60)

    def evaluate(label, scores, cuts=common, fragments=raw):
        guesses = choose(rows, (owners, fragments), scores, cuts)
        report(rows, guesses, label)

    print(*VERTICALS, "Macro-F1")
    rules = [next(reversed(list(candidates(r["payload"]))), "NONE") for r in rows]
    report(rows, rules, "Rules")
    cpu = np.load("work/cpu_val.npy")
    evaluate("CPU", cpu, dict(zip(VERTICALS, [.405, .435, .332, .218])))
    individual = checkpoint_average("roberta_42", "val", owners)
    joint = checkpoint_average("joint_roberta_21", "val", owners)
    evaluate("Individual", individual)
    evaluate("Joint", joint)
    evaluate("Neural only", (.5 * joint + .3 * individual) / .8)
    scores = combine("val", indices[1])
    evaluate("Ensemble", scores)
    evaluate("V1", scores, first)
    values, fragments = refine(rows, scores)
    evaluate("V2", values, first, fragments)
    folded = .5 * family("joint_roberta", indices)[1] + .3 * family("roberta", indices)[1] + .2 * cpu
    mask = np.array([rows[k]["vertical"] == "Transport" for k in owners])
    scores = np.where(mask, folded, scores)
    values, fragments = refine(rows, scores)
    evaluate("V2 + Transport CV", values, first, fragments)
    values, fragments = adjust(rows, scores)
    evaluate("Updated rules", values, first, fragments)
    evaluate("V3", values, THRESHOLDS, fragments)


if __name__ == "__main__":
    main()
