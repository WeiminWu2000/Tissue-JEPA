"""Create the article's data download and paired score plot using the standard library."""

import csv, json
from pathlib import Path
from statistics import mean

d = Path("evidence")
data = json.loads((d / "scores.json").read_text())
seeds = ["17", "42", "73"]
current = {s + a for s in seeds for a in "BSC"} | {"fixed"}
with (d / "scores.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        [
            "section",
            "n",
            "model",
            "macro_f1_percent",
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
            "L6",
            "WM",
        ]
    )
    for sec, row in data.items():
        for k, m in row["metrics"].items():
            writer.writerow(
                [sec, row["n"], k, *[f"{100 * v:.6f}" for v in [m["macro"], *m["f1"]]]]
            )
z = {k: 100 * v["macro"] for k, v in data["pooled"]["metrics"].items()}
best = max(z.keys() - current, key=z.get)


def scores(a):
    return [z[s + a] for s in seeds] if a in ("B", "C", "S") else [z[a]]


svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 456" role="img" aria-labelledby="title desc"><title id="title">Br8100 macro-F1 across three training seeds</title><desc id="desc">Dots show individual runs. The Tissue-JEPA mean is 71.636 percent. The shuffled-target mean is 71.559 percent.</desc><rect width="960" height="456" fill="#fff" rx="14"/><g font-family="Arial,sans-serif" fill="#292439">'
]


def label(x, y, t, size=19, weight=400, anchor="start", color="#292439"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{t}</text>'
    )


def pos(v):
    return 250 + (v - 69.5) * 226


label(28, 39, "Cortical layer prediction", 26, 700)
label(28, 69, "Macro-F1 (%)  ·  3,110 spots from four sections", 18, color="#696379")
label(920, 69, "Mean", 18, 700, "end")
for i in [69.5, 70, 70.5, 71, 71.5, 72]:
    x = pos(i)
    svg.append(f'<path d="M{x} 93 V366" stroke="#e4dfeb"/>')
    label(x, 393, f"{i:.1f}", 17, 400, "middle")
for j, (a, title) in enumerate(
    [
        ("B", "Supervised"),
        (best, "Best prior control"),
        ("fixed", "Matched fixed"),
        ("S", "Shuffled targets"),
        ("C", "Tissue-JEPA"),
    ]
):
    y = 119 + 55 * j
    vals = scores(a)
    color = "#6941a5" if a == "C" else "#187c77" if a == "S" else "#55546d"
    label(28, y + 7, title, 20, 700 if a == "C" else 400, color=color)
    label(920, y + 7, f"{mean(vals):.3f}", 21, 700, "end", color)
    if len(vals) > 1:
        svg.append(
            f'<path d="M{pos(min(vals))} {y} H{pos(max(vals))}" stroke="{color}" stroke-width="2"/>'
        )
        for v in vals:
            svg.append(
                f'<circle cx="{pos(v)}" cy="{y}" r="6.5" fill="{color}" stroke="white" stroke-width="1.5"/>'
            )
    else:
        svg.append(
            f'<rect x="{pos(vals[0]) - 6}" y="{y - 6}" width="12" height="12" fill="{color}"/>'
        )
label(
    28,
    435,
    "Dots show seeds 17, 42 and 73. Squares show single fixed classifiers.",
    17,
    color="#696379",
)
svg.append("</g></svg>")
(d / "results.svg").write_text("\n".join(svg))
