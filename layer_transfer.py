"""Train matched readouts on development data, then freeze and replay Br8100."""

import sys
from common import A, R, check, save, read, stamp, np, now, seeds
from invariant import D, observed, fit_pre, transform, development
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from scipy.special import expit, softmax
from metrics import metrics
from features import weights
from features import conditional

E = R / "invariant"
E.mkdir(exist_ok=True)
tags = [f"{s}{a}" for s in seeds for a in "BSC"]
scales = [0.1, 0.25, 0.5]


def branch(v, r, g, selected, stats):
    return np.c_[
        0.1 * normalize(v - stats["v"]),
        0.25 * normalize(r - stats["r"]),
        normalize(g - stats["g"]) / np.sqrt(2),
        selected / np.sqrt(2),
    ]


def fit(x, y, tr, pair):
    def model(mask):
        m = LogisticRegression(C=1, max_iter=2000, tol=1e-5).fit(
            x[mask], y[mask], sample_weight=weights(y[mask], 0.5)
        )
        assert m.n_iter_.max() < 2000
        return m

    a, b = model(tr), model(pair)
    return dict(W=a.coef_, b=a.intercept_, U=b.coef_, c=b.intercept_)


def apply(x, model):
    p = softmax(x @ model["W"].T + model["b"], axis=1)
    q = expit(x @ model["U"].T + model["c"])
    return conditional(p, np.c_[1 - q, q])


def protocol():
    f = D / "plan.json"
    if not f.exists():
        save(
            f,
            dict(
                utc=now(),
                scales=scales,
                criterion="Use the selected donor-transfer panel and original variance panel with equal squared norm, plus original frozen channels. Fit the L2/L3 contrast only on training sections containing both layers. Choose latent scale by validation macro-F1 averaged over B and C and seeds, ties to smaller. Retain S and the matched fixed model. Br8100 is an exploratory replay.",
                hashes=stamp(
                    [
                        "layer_transfer.py",
                        "invariant.py",
                        "invariant_latent.py",
                        "metrics.py",
                        "features.py",
                        D / "screen_results.json",
                        D / "dev.json",
                        A / "crossfit/candidate.json",
                        A / "ring_counts.json",
                        A / "cache.json",
                    ]
                ),
            ),
        )
    check(read(f)["hashes"])
    return f


def train():
    if (D / "lock.json").exists():
        check(read(D / "lock.json")["hashes"])
        return
    plan = protocol()
    for f in ["screen", "screen_results", "dev"]:
        check(read(D / f"{f}.json")["hashes"])
    mode, n, project = read(D / "screen_results.json")["choice"].split("-")
    rows, idx, y, tr, _ = development()
    sec = np.array([rows[i]["section"] for i in idx])
    pair = (
        tr
        & np.isin(y, [1, 2])
        & np.isin(
            sec, [s for s in np.unique(sec[tr]) if {1, 2} <= set(y[tr & (sec == s)])]
        )
    )
    assert set(np.unique(sec[pair])) == {"151507", "151508", "151509"}
    raw = observed(rows, idx)
    pre = fit_pre(raw[tr], y[tr], sec[tr], mode, int(n))
    sel = transform(raw, pre, bool(int(project)))
    v, r, g = [np.load(A / f"{k}.npy")[idx] for k in ("frozen", "ring", "ring_counts")]
    np.testing.assert_array_equal(raw[:, read(A / "ring_counts.json")["genes"]], g)
    stats = dict(v=v[tr].mean(0), r=r[tr].mean(0), g=g[tr].mean(0))
    np.savez(D / "stats.npz", **stats, **pre, project=int(project))
    z = branch(v, r, g, sel, stats)
    h = np.load(D / "dev.npz")
    np.testing.assert_array_equal(h["idx"], idx)
    results = {}
    models = {}
    for tag in ["fixed", *tags]:
        results[tag] = {}
        for scale in [0] if tag == "fixed" else scales:
            x = z if tag == "fixed" else np.c_[z, scale * h[tag]]
            m = fit(x, y, tr, pair)
            models[tag, scale] = m
            results[tag][scale] = metrics(y[~tr], apply(x[~tr], m))
        print(
            tag,
            [round(rec["macro"] * 100, 3) for rec in results[tag].values()],
            flush=True,
        )
    avg = {
        a: np.mean([results[k][a]["macro"] for k in tags if k[-1] in "BC"])
        for a in scales
    }
    choice = max(scales, key=avg.get)
    files = [D / "stats.npz", plan, E / "validation.json"]
    for tag in ["fixed", *tags]:
        f = D / f"{tag}.npz"
        np.savez(f, **models[tag, 0 if tag == "fixed" else choice])
        files.append(f)
    save(E / "validation.json", dict(results=results, paired_mean=avg, choice=choice))
    save(D / "lock.json", dict(utc=now(), choice=choice, hashes=stamp(files)))
    print("selected", choice, avg, flush=True)


def predict():
    check(read(D / "lock.json")["hashes"])
    check(read(D / "test.json")["hashes"])
    if (D / "predictions.json").exists():
        check(read(D / "predictions.json")["hashes"])
        return
    choice = read(D / "lock.json")["choice"]
    rows = read(A / "centers.json")
    ix = np.flatnonzero([r["split"] == "test" for r in rows])
    assert len(ix) == 3110 and {rows[i]["donor"] for i in ix} == {"Br8100"}
    assert [rows[i]["id"] for i in ix] == read(R / "index.json")["ids"]
    pre = np.load(D / "stats.npz")
    raw = observed(rows, ix)
    sel = transform(raw, pre, bool(pre["project"]))
    v, r, g = [np.load(A / f"{k}.npy")[ix] for k in ("frozen", "ring", "ring_counts")]
    np.testing.assert_array_equal(raw[:, read(A / "ring_counts.json")["genes"]], g)
    z = branch(v, r, g, sel, pre)
    h = np.load(D / "test.npz")
    np.testing.assert_array_equal(h["idx"], ix)
    out = {}
    for tag in ["fixed", *tags]:
        x = z if tag == "fixed" else np.c_[z, choice * h[tag]]
        out[tag] = apply(x, np.load(D / f"{tag}.npz"))
    np.savez(E / "predictions.npz", **out)
    save(
        D / "predictions.json",
        dict(
            utc=now(),
            hashes=stamp(
                [
                    E / "predictions.npz",
                    D / "lock.json",
                    D / "test.json",
                    R / "index.json",
                    "layer_transfer.py",
                ]
            ),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "predict":

        def guard(event, args):
            if event == "open" and any(
                k in str(args[0])
                for k in [
                    "labels.json",
                    "references.json",
                    "annotations.csv",
                    "target.npy",
                    "teacher_only",
                ]
            ):
                raise RuntimeError(str(args[0]))

        sys.addaudithook(guard)
        predict()
