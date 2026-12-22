"""A count-preserving extension using the same six observed spots only."""

from common import *
from scipy.sparse import csr_matrix


def pool(x, rows, hidden):
    # Subset the raw matrix before performing any normalization or reduction.
    ring = np.asarray([r["ring"] for r in rows])
    idx, local = np.unique(ring.ravel(), return_inverse=True)
    assert hidden.isdisjoint(idx) and ring.shape == (len(rows), 6)
    observed = x[idx].astype("f")
    link = csr_matrix(
        (np.ones(len(local), "f"), local, np.arange(0, len(local) + 1, 6)),
        shape=(len(rows), len(idx)),
    )
    pooled = link @ observed
    norm = 1e4 / np.maximum(1, np.asarray(pooled.sum(1)).ravel())
    z = pooled.multiply(norm[:, None]).tocsr()
    z.data = np.log1p(z.data)
    return z


def build():
    from inputs import matrix

    rows = read(A / "centers.json")
    tr = np.array([r["split"] == "train" for r in rows])
    x, _ = matrix()
    hidden = {r["index"] for r in read(A / "mask.json")}
    z = pool(x, rows, hidden)
    zi = z[tr]
    var = (zi.power(2).mean(0) - np.square(zi.mean(0))).A1
    genes = np.argsort(-var, kind="stable")[:2048]
    ref = z[:, genes].toarray()
    del z, zi
    rng = np.random.default_rng(42)
    for i in sorted(hidden):
        s = slice(x.indptr[i], x.indptr[i + 1])
        x.data[s] = rng.random(s.stop - s.start) * 10000
        x.indices[s] = np.sort(rng.choice(x.shape[1], s.stop - s.start, replace=False))
    rebuilt = pool(x, rows, hidden)[:, genes].toarray()
    assert np.array_equal(ref, rebuilt)
    np.save(A / "ring_counts.npy", ref)
    save(
        A / "ring_counts.json",
        dict(
            genes=genes,
            variance=var[genes],
            train=int(tr.sum()),
            max_change=float(np.max(np.abs(ref - rebuilt))),
            hashes=stamp(
                [A / "ring_counts.npy", "context_features.py", A / "centers.json"]
            ),
        ),
    )


if __name__ == "__main__":
    build()
