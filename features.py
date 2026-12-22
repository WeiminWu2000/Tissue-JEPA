from common import A, read, np
from sklearn.preprocessing import normalize


def development():
    rows = read(A / "centers.json")
    ix = np.array([i for i, r in enumerate(rows) if r["split"] != "test"])
    lab = {**read(A / "train_labels.json"), **read(A / "val_labels.json")}
    y = np.array([lab[rows[i]["id"]] for i in ix])
    tr = np.array([rows[i]["split"] == "train" for i in ix])
    donor = np.array([rows[i]["donor"] for i in ix])
    return rows, ix, y, tr, donor


def inputs(idx, a):
    x = [np.load(A / (k + ".npy"))[idx] for k in ["frozen", "ring", "ring_counts"]]
    return [normalize(z - z[a].mean(0)) for z in x]


def weights(y, exp):
    w = np.bincount(y)[y].astype(float) ** (-exp)
    return w / w.mean()


def conditional(p, q):
    out = p.copy()
    out[:, 1:3] = p[:, 1:3].sum(1, keepdims=True) * q
    np.testing.assert_allclose(out.sum(1), 1)
    np.testing.assert_allclose(p[:, 1:3].sum(1), out[:, 1:3].sum(1))
    np.testing.assert_array_equal(p[:, [0, 3, 4, 5, 6]], out[:, [0, 3, 4, 5, 6]])
    return out
