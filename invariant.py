"""Training-only layer contrasts and nuisance projection for six-spot rings."""

from common import A, np, save, stamp, check, read, now
from features import development
from context_features import pool
from inputs import matrix
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from features import weights
from metrics import metrics

D = A / "invariant"
D.mkdir(exist_ok=True)


def observed(rows, idx):
    raw, _ = matrix()
    z = pool(raw, [rows[i] for i in idx], {r["index"] for r in read(A / "mask.json")})
    return z.toarray()


def contrasts(x, y, sec):
    # One-vs-rest effect sizes within each training section. A missing layer
    # contributes neither positive nor negative observations to its own score.
    values = []
    for s in np.unique(sec):
        m = sec == s
        t = x[m]
        u = y[m]
        mean = t.mean(0)
        sd = np.sqrt(t.var(0) + 0.01)
        values.append(
            [
                (t[u == c].mean(0) - mean) / sd
                if np.any(u == c)
                else np.full_like(mean, np.nan)
                for c in range(7)
            ]
        )
    z = np.asarray(values)
    active = ~np.isnan(z[:, :, 0]).all(0)
    z = z[:, active]
    score = np.abs(np.nanmean(z, 0)) / (1 + np.nanstd(z, 0))
    # Equalize the number of top ranked features contributed by each layer.
    return (
        np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable")
        .min(0)
        .argsort(kind="stable")
    )


def fit_pre(x, y, sec, mode, n):
    genes = (
        contrasts(x, y, sec)[:n]
        if mode != "variance"
        else np.argsort(-x.var(0), kind="stable")[:n]
    )
    a = x[:, genes]
    mu = a.mean(0)
    sd = np.sqrt(a.var(0) + 0.01) if mode == "standard" else np.ones_like(mu)
    a = (a - mu) / sd
    # Section-specific offsets estimated from differences within shared layers.
    offsets = []
    for s in np.unique(sec):
        delta = [
            a[(y == c) & (sec == s)].mean(0) - a[y == c].mean(0)
            for c in np.unique(y[sec == s])
        ]
        offsets.append(np.mean(delta, 0))
    basis = np.linalg.svd(np.asarray(offsets, dtype="d"), full_matrices=False)[2][
        :-1
    ].astype("f")
    return dict(genes=genes, mu=mu, sd=sd, basis=basis)


def transform(x, pre, project=True):
    h = (x[:, pre["genes"]] - pre["mu"]) / pre["sd"]
    if project:
        b = pre["basis"]
        h = h - (h @ b.T) @ b
    return normalize(h)


def probe(x, y, tr, va):
    clf = LogisticRegression(max_iter=1500, tol=1e-5).fit(
        x[tr], y[tr], sample_weight=weights(y[tr], 0.5)
    )
    p = np.zeros((va.sum(), 7))
    p[:, clf.classes_] = clf.predict_proba(x[va])
    return metrics(y[va], p)


def screen():
    rows, idx, y, tr, d = development()
    sec = np.array([rows[i]["section"] for i in idx])
    assert all(rows[i]["split"] != "test" for i in idx)
    cfg = [
        (mode, n, project)
        for mode in ("variance", "marker", "standard")
        for n in (256, 1024, 2048)
        for project in (False, True)
    ]
    protocol = D / "screen.json"
    if not protocol.exists():
        save(
            protocol,
            dict(
                utc=now(),
                configs=cfg,
                selection="Choose highest average of the two opposite-donor macro-F1 scores. Break ties by pooled validation. No test scores used.",
                hashes=stamp(
                    [
                        "invariant.py",
                        "context_features.py",
                        "inputs.py",
                        A / "mask.json",
                        A / "centers.json",
                        A / "train_labels.json",
                        A / "val_labels.json",
                    ]
                ),
            ),
        )
    check(read(protocol)["hashes"])
    x = observed(rows, idx)
    out = {}
    for src in [*np.unique(d), "both"]:
        a = tr if src == "both" else tr & (d == src)
        b = ~tr if src == "both" else ~tr & (d != src)
        pre = None
        for mode, n, project in cfg:
            key = f"{mode}-{n}-{int(project)}"
            if not project:
                pre = fit_pre(x[a], y[a], sec[a], mode, n)
            h = transform(x, pre, project)
            ans = probe(h, y, a, b)
            out.setdefault(key, {})[src] = ans
            print(src, key, round(ans["macro"], 5), flush=True)

    def rank(k):
        return np.mean([out[k][j]["macro"] for j in np.unique(d)]), out[k]["both"][
            "macro"
        ]

    choice = max(out, key=rank)
    save(
        D / "screen_results.json",
        dict(choice=choice, results=out, hashes=stamp([protocol])),
    )
    print("choice", choice, rank(choice), flush=True)


if __name__ == "__main__":
    screen()
