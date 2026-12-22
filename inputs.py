from common import *
import pandas as pd
from scipy.sparse import csr_matrix
from PIL import Image


def matrix():
    genes = pd.read_csv("raw/genes.csv", keep_default_na=False).name.to_numpy()
    counts = csr_matrix(
        (
            np.fromfile("raw/x.bin", "f8"),
            np.fromfile("raw/i.bin", "i4"),
            np.fromfile("raw/p.bin", "i4"),
        ),
        shape=(47681, len(genes)),
    )
    assert (
        counts.has_sorted_indices
        and np.isfinite(counts.data).all()
        and counts.data.min() >= 0
    )
    return counts, genes


def rank(x, g):
    house = set(pd.read_csv("raw/housekeeping_genes.csv").genesymbol)
    use = np.array(
        [bool(n) and "." not in n and "-" not in n and n not in house for n in g]
    )
    names = g[use]
    z = x[:, use]
    sent = []
    for a, b in zip(z.indptr, z.indptr[1:]):
        top = np.argsort(-z.data[a:b], kind="stable")[:50]
        cols = z.indices[a:b][top]
        if len(cols) < 50:
            cols = np.argsort(
                -np.bincount(z.indices[a:b], weights=z.data[a:b], minlength=len(names)),
                kind="stable",
            )[:50]
        sent.append(" ".join(names[cols]))
    return sent


def context(x, g, mask):
    hidden = {r["index"] for r in mask}
    idx = sorted({j for r in mask for j in r["ring"]})
    assert hidden.isdisjoint(idx)
    return idx, rank(x[idx], g)


def crops(rows):
    last = None
    for r in rows:
        if last != r["section"]:
            last = r["section"]
            im = Image.open("raw/" + last + ".png").convert("RGB")
        yield im.crop(r["bbox"])


def prepare():
    mask = read(A / "mask.json")
    x, g = matrix()
    idx, sent = context(x, g, mask)
    # Replace hidden rows in a private copy, before any filtering or ranking.
    alt = x.copy()
    gen = np.random.default_rng(42)
    for r in mask:
        a, b = x.indptr[r["index"] : r["index"] + 2]
        alt.data[a:b] = gen.random(b - a) * 1e4
    ix, changed = context(alt, g, mask)
    assert ix == idx and changed == sent
    del alt
    m = dict(zip(idx, sent))
    obs = pd.read_csv("raw/spots.csv")
    ann = pd.read_csv("raw/annotations.csv")
    assert np.array_equal(obs.sample_name, ann.section) and np.array_equal(
        obs.barcode, ann.barcode
    )
    assert set(ann.label.dropna()) == set(labels)
    eligible = []
    stats = {}
    for sec, geo in read(A / "geometry.json").items():
        group = [r for r in mask if r["section"] == sec]
        seen = ann.label[ann.section == int(sec)]
        stat = dict(
            all_counts=seen.fillna("NA").value_counts().to_dict(),
            selected=len(group),
            bad_crop=0,
            bad_ring=0,
            missing=0,
            scored={n: 0 for n in labels},
        )
        for r in group:
            i = r["index"]
            assert r["id"] == sec + "|" + obs.barcode[i]
            if not r["crop"]:
                stat["bad_crop"] += 1
                continue
            if not all(m[j] for j in r["ring"]):
                stat["bad_ring"] += 1
                continue
            if ann.label[i] not in labels:
                stat["missing"] += 1
                continue
            stat["scored"][ann.label[i]] += 1
            eligible.append(r)
        stats[sec] = stat
    save(A / "coverage.json", stats)
    save(A / "centers.json", eligible)
    tr = [r["index"] for r in eligible if r["split"] == "train"]
    teacher = rank(x[tr], g)
    assert all(teacher)
    keep = sorted({j for r in eligible for j in r["ring"]})
    save(A / "observed.json", dict(rows=keep, text=[m[j] for j in keep]))
    save(A / "teacher_only.json", dict(rows=tr, text=teacher))
    for split in ("train", "val", "test"):
        refs = {
            r["id"]: labels.index(ann.label[r["index"]])
            for r in eligible
            if r["split"] == split
        }
        save(A / (split + "_labels.json"), refs)
        print(split, len(refs))
    test = [r for r in eligible if r["split"] == "test"]
    save(
        R / "index.json",
        dict(ids=[r["id"] for r in test], sections=[r["section"] for r in test]),
    )
    for seed in seeds:
        rng = np.random.RandomState(seed)
        np.save(
            A / f"order{seed}.npy",
            np.stack([rng.permutation(len(tr)) for _ in range(12)]),
        )
    save(
        A / "leakage.json",
        dict(
            hidden=len(mask),
            observed=len(keep),
            teacher=len(tr),
            replaced_context_identical=True,
            rebuilt_hash=key("\n".join(changed)),
            original_hash=key("\n".join(sent)),
        ),
    )


if __name__ == "__main__":
    prepare()
