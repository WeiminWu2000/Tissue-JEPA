"""Fit the 55 reference configurations from training centers only."""

from common import A, R, np, read, save, stamp, now
from features import inputs, weights, conditional
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit, softmax


def fit(x, y, exp, C):
    w = weights(y, exp)

    def train(t):
        if len(set(t)) == 1:
            return np.zeros((1, x.shape[1])), np.array([40.0 if t[0] else -40.0])
        m = LogisticRegression(max_iter=2000, C=C, tol=1e-5).fit(x, t, sample_weight=w)
        return m.coef_, m.intercept_

    params = [train(y)] + [train(y > j) for j in range(6)]
    return (
        np.vstack([z[0] for z in params]),
        np.hstack([z[1] for z in params]),
        np.unique(y),
    )


def probs(x, params):
    W, b, c = params
    scores = x @ W.T + b
    nom = np.zeros((len(x), 7))
    nom[:, c] = softmax(scores[:, : len(c)], axis=1)
    p = np.sort(expit(scores[:, len(c) :]), axis=1)[:, ::-1]
    ordp = -np.diff(p, axis=1, prepend=1.0, append=0.0)
    return nom, ordp


def run():
    rows = read(A / "centers.json")
    tr = np.array([r["split"] == "train" for r in rows])
    te = np.array([r["split"] == "test" for r in rows])
    refs = read(A / "train_labels.json")
    y = np.array([refs[row["id"]] if row["split"] == "train" else -1 for row in rows])
    assert [r["id"] for r in rows if r["split"] == "test"] == read(R / "index.json")[
        "ids"
    ]
    v, r, g = inputs(np.arange(len(rows)), tr)
    raw_v, raw_r = (np.load(A / f"{k}.npy") for k in ["frozen", "ring"])
    z = np.c_[0.1 * v, 0.25 * r, g]
    out = {}
    for name, x in [
        ("image", raw_v),
        ("joint", np.c_[raw_v, raw_r]),
        ("counts", g),
        ("ring", raw_r),
        ("revised", np.c_[0.35 * v, r, g]),
    ]:
        for kind in (
            ["logistic", "knn"]
            if name in ("image", "joint")
            else ["logistic", "logistic10", "knn"]
        ):
            model = (
                KNeighborsClassifier(n_neighbors=15, metric="cosine")
                if kind == "knn"
                else LogisticRegression(
                    C=10 if kind == "logistic10" else 1,
                    class_weight="balanced",
                    max_iter=2000,
                )
            )
            out[f"{name}_{kind}"] = model.fit(x[tr], y[tr]).predict_proba(x[te])
    for name, x in [("counts", g), ("balanced", z)]:
        for power in [0.5, 1.0]:
            for C in [1.0, 10.0]:
                p, q = probs(x[te], fit(x[tr], y[tr], power, C))
                for key, arr in [
                    ("nominal", p),
                    ("ordered", q),
                    ("blend", (p + q) / 2),
                ]:
                    out[f"{name}_w{power}_C{C}_{key}"] = arr
            if name == "balanced":
                for kind in ["all", "both_layers", "alternate_weight"]:
                    pair = tr & np.isin(y, [1, 2])
                    if kind == "both_layers":
                        pair &= np.array([row["donor"] == "Br5292" for row in rows])
                    w = weights(
                        y[pair], 1.5 - power if kind == "alternate_weight" else power
                    )
                    binary = LogisticRegression(C=1, tol=1e-5, max_iter=2000).fit(
                        x[pair], y[pair], sample_weight=w
                    )
                    out[f"conditional_{power}_{kind}"] = conditional(
                        out[f"balanced_w{power}_C1.0_nominal"],
                        binary.predict_proba(x[te]),
                    )
    for name, x in [("counts", g), ("joint", z)]:
        for flag in ["uniform", "balanced"]:
            for kind, model in [
                ("ridge", RidgeClassifier()),
                ("rbf_svc", SVC(kernel="rbf", cache_size=512)),
                (
                    "extra_trees",
                    ExtraTreesClassifier(n_estimators=300, n_jobs=3, random_state=42),
                ),
            ]:
                model.fit(
                    x[tr], y[tr], sample_weight=weights(y[tr], int(flag == "balanced"))
                )
                out[f"{name}_{kind}_{flag}"] = np.eye(7)[model.predict(x[te])]
                print(name, kind, flag, flush=True)
    assert len(out) == 55
    np.savez(R / "controls.npz", **out)
    save(
        A / "controls.json",
        dict(
            utc=now(),
            hashes=stamp(
                [R / "controls.npz", "controls.py", "features.py", R / "index.json"]
            ),
        ),
    )


if __name__ == "__main__":
    run()
