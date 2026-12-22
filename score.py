"""Verify published summaries without downloads, or score a fresh reconstruction."""

import argparse
from common import A, R, read, check, np, save, seeds
from metrics import metrics


def score():
    check(read(A / "invariant/predictions.json")["hashes"])
    check(read(A / "controls.json")["hashes"])
    index = read(R / "index.json")
    labels = read(A / "test_labels.json")
    assert len(labels) == len(index["ids"]) == 3110 and set(index["ids"]) == set(labels)
    y = np.array([labels[i] for i in index["ids"]])
    sec = np.array(index["sections"])
    pred = dict(np.load(R / "invariant/predictions.npz"))
    controls = dict(np.load(R / "controls.npz"))
    assert len(pred) == 10 and len(controls) == 55
    result = {}
    for k in ["pooled", *np.unique(sec)]:
        use = np.ones(len(sec), bool) if k == "pooled" else sec == k
        result[k] = dict(
            n=int(use.sum()),
            metrics={
                t: metrics(y[use], p[use]) for t, p in {**pred, **controls}.items()
            },
        )
    save(R / "scores.json", result)
    return result


def verify(records):
    methods = {str(s) + arm for s in seeds for arm in "BSC"} | {"fixed"}
    total = {}
    assert len(records) == 5 and records["pooled"]["n"] == 3110
    for section, row in records.items():
        scores = {}
        assert len(row["metrics"]) == 65
        for tag, rec in row["metrics"].items():
            mat = np.array(rec["confusion"])
            assert mat.shape == (7, 7) and mat.sum() == row["n"] and mat.min() >= 0
            if section != "pooled":
                total[tag] = total.get(tag, 0) + mat
            f = 2 * mat.diagonal() / np.maximum(1, mat.sum(1) + mat.sum(0))
            np.testing.assert_allclose(f, rec["f1"])
            np.testing.assert_array_equal(mat.sum(1), rec["support"])
            scores[tag] = float(f[mat.sum(1) > 0].mean())
            np.testing.assert_allclose(scores[tag], rec["macro"])
        means = {a: np.mean([scores[str(s) + a] for s in seeds]) for a in "BSC"}
        high = max(scores[k] for k in scores.keys() - methods)
        print(
            section,
            *(
                f"{k} {100 * x:.3f}"
                for k, x in {
                    **means,
                    "fixed": scores["fixed"],
                    "best prior": high,
                }.items()
            ),
        )
    for k, m in total.items():
        np.testing.assert_array_equal(m, records["pooled"]["metrics"][k]["confusion"])
    print("Verified 325 confusion matrices and all four section totals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    verify(score() if args.recompute else read("evidence/scores.json"))
