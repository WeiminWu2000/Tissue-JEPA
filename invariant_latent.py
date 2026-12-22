"""Extract matched representations without labels, logits or teacher vectors."""

import sys

from common import A, read, check, np, stamp, save, seeds, now
import train as engine
from model import torch


def deny_labels(event, args):
    if event == "open" and any(
        k in str(args[0])
        for k in (
            "labels.json",
            "teacher_only",
            "target.npy",
            "anchor.npz",
            "references.json",
            "annotations.csv",
        )
    ):
        raise RuntimeError(f"Forbidden inference input {args[0]}")


from invariant import D


@torch.no_grad()
def extract(split):
    assert split in ("dev", "test")
    if split == "test":
        check(read(D / "lock.json")["hashes"])
    path = D / f"{split}.json"
    if path.exists():
        check(read(path)["hashes"])
        return
    rows = read(A / "centers.json")
    idx = np.asarray(
        [i for i, r in enumerate(rows) if (r["split"] == "test") == (split == "test")]
    )
    assert len(idx) == (3110 if split == "test" else 7287)
    source = A / "crossfit"
    lock = read(source / "candidate.json")["hashes"]
    check(
        {
            str(source / k / "lock.json"): lock[str(source / k / "lock.json")]
            for k in ["BC", "S"]
        }
    )
    x, r = engine.load_inputs(inference=True)
    g = torch.from_numpy(np.load(A / "ring_counts.npy")).cuda()
    tail = engine.pretrained()
    out = {"idx": idx}
    for arm in "BSC":
        root = source / ("S" if arm == "S" else "BC")
        check(read(root / "lock.json")["hashes"])
        for s in seeds:
            a = "C" if arm == "S" else arm
            model = engine.Model(
                tail, [torch.zeros(k) for k in [768, 768, 2055]], a, True, False
            )
            model.load_state_dict(
                torch.load(
                    root / f"{s}{a}.best.pt", map_location="cpu", weights_only=True
                )
            )
            model.cuda().eval()
            parts = []
            for i in torch.as_tensor(idx, device="cuda").split(64):
                # Log probabilities are added after h and cannot affect it.
                _, h = model(x[i], r[i], torch.nn.functional.pad(g[i], (0, 7)))
                parts.append(torch.nn.functional.normalize(h))
            out[f"{s}{arm}"] = torch.cat(parts).cpu().numpy()
            print(now(), split, s, arm, flush=True)
    file = D / f"{split}.npz"
    np.savez(file, **out)
    save(
        path,
        dict(
            utc=now(),
            hashes=stamp(
                [
                    file,
                    "invariant_latent.py",
                    source / "candidate.json",
                    "model.py",
                    "train.py",
                ]
            ),
        ),
    )


if __name__ == "__main__":
    sys.addaudithook(deny_labels)
    extract(sys.argv[1])
