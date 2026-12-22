from common import *
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

offsets = [(0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1)]


def mask(section, rows):
    grid = {(r.row, r.col): i for i, r in rows.iterrows()}
    assert len(grid) == len(rows)
    rings = {}
    blocked = set()
    for (y, x), i in grid.items():
        ring = [grid.get((y + a, x + b)) for a, b in offsets]
        if None not in ring:
            rings[i] = ring
    order = sorted(
        rings, key=lambda i: key(f"jepa-v1|{section}|{rows.at[i, 'barcode']}")
    )
    return rings, order


def main():
    df = pd.read_csv("raw/spots.csv")
    assert not df.duplicated(["sample_name", "barcode"]).any()
    df = df[df.tissue == 1]
    donors = sorted(df.subject.unique())
    assert len(donors) == 3
    records = []
    stats = {}
    overlay = None
    for donor in donors:
        sections = sorted(df[df.subject == donor].sample_name.unique())
        assert len(sections) == 4
        for sec in sections:
            s = str(sec)
            d = df[df.sample_name == sec].copy()
            assert set(d.subject) == {donor}
            split = (
                "test"
                if donor == donors[-1]
                else "val"
                if sec == sections[-1]
                else "train"
            )
            im = Image.open("raw/" + s + ".png").convert("RGB")
            sf = read("raw/" + s + ".json")
            xy = (
                d[["imagecol", "imagerow"]]
                * sf["tissue_hires_scalef"]
                / sf["tissue_lowres_scalef"]
            )
            points = xy.to_numpy()
            nn = cKDTree(points).query(points, k=2)[0][:, 1]
            dist = np.median(nn)
            side = round(2 * dist)
            rings, order = mask(s, d)
            used = set()
            lengths = []
            n = 0
            co = dict(zip(d.index, points))
            for i in order:
                ring = rings[i]
                lengths.extend(
                    np.linalg.norm(np.array([co[j] for j in ring]) - co[i], axis=1)
                )
                if used.intersection(ring):
                    continue
                used.add(i)
                x, y = co[i]
                x0 = round(x - side / 2)
                y0 = round(y - side / 2)
                valid = (
                    x0 >= 0
                    and y0 >= 0
                    and x0 + side <= im.width
                    and y0 + side <= im.height
                )
                records.append(
                    dict(
                        section=s,
                        donor=donor,
                        split=split,
                        index=i,
                        id=s + "|" + d.at[i, "barcode"],
                        ring=ring,
                        x=x,
                        y=y,
                        neighbors=[co[j] for j in ring],
                        bbox=[x0, y0, x0 + side, y0 + side],
                        crop=valid,
                    )
                )
            ratios = np.percentile(lengths, [0, 50, 100]) / dist
            assert 0.85 < ratios[0] and ratios[-1] < 1.15, ratios
            stats[s] = dict(
                donor=donor,
                split=split,
                in_tissue=len(d),
                complete=len(order),
                selected=len(used),
                dimensions=im.size,
                spacing=dist,
                side=side,
                offset_distance_ratios=ratios,
                scale=sf,
            )
            if overlay is None:
                draw = ImageDraw.Draw(im)
                for i in used:
                    x, y = co[i]
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="lime", width=2)
                draw.rectangle(records[0]["bbox"], outline="cyan", width=3)
                im.thumbnail((840, 840))
                im.save("figures/train_overlay.png")
                overlay = s
    assert not {r["index"] for r in records}.intersection(
        j for r in records for j in r["ring"]
    )
    save(A / "mask.json", records)
    save(A / "geometry.json", stats)
    print(len(records), overlay)


if __name__ == "__main__":
    main()
