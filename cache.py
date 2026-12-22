from foundation import *
from inputs import crops


def run():
    model, tx, tok = load()
    rows = read(A / "centers.json")
    v = model.visual
    torch.save(Tail(v).state_dict(), A / "tail_weights.pt")
    blocks = []
    with torch.inference_mode():
        for part in ("observed", "teacher_only"):
            data = read(A / (part + ".json"))
            text = data["text"]
            out = []
            for i in range(0, len(text), 1024):
                path = A / f"{part}-{i}.npy"
                if not path.exists():
                    arr = []
                    for j in range(i, min(len(text), i + 1024), 128):
                        ids = tok(text[j : j + 128]).cuda()
                        arr.append(model.encode_text(ids).float().cpu().numpy())
                    tmp = A / "batch.npy"
                    np.save(tmp, np.concatenate(arr))
                    tmp.replace(path)
                out.append(np.load(path))
                blocks.append(path)
                print(now(), part, i, flush=True)
            z = np.vstack(out)
            assert len(z) == len(text) and np.allclose(
                np.linalg.norm(z, axis=1), 1, atol=1e-5
            )
            np.save(A / (part + ".npy"), z)
            if part == "observed":
                ids = {k: i for i, k in enumerate(data["rows"])}
                r = np.array([[ids[j] for j in row["ring"]] for row in rows])
                ring = F.normalize(torch.from_numpy(z[r].mean(1)), dim=-1)
                np.save(A / "ring.npy", ring.numpy())
            else:
                t = F.normalize(torch.from_numpy(z - z.mean(0)), dim=-1, eps=1e-8)
                assert torch.isfinite(t).all() and t.var(0).mean() > 0
                np.save(A / "target.npy", t.numpy())
        tail = Tail(v)
        frozen = []
        for i in range(0, len(rows), 256):
            path = A / f"prefix-{i}.npy"
            end = min(i + 256, len(rows))
            if not path.exists():
                buf = []
                for j in range(i, end, 32):
                    x = torch.stack([tx(im) for im in crops(rows[j : j + 32])]).cuda()
                    z = prefix(v, x).half()
                    assert torch.isfinite(z).all()
                    buf.append(z.cpu().numpy())
                tmp = A / "batch.npy"
                np.save(tmp, np.concatenate(buf))
                tmp.replace(path)
            z = np.load(path)
            assert z.shape == (end - i, 257, 1024)
            for j in range(0, len(z), 32):
                frozen.append(
                    tail(torch.from_numpy(z[j : j + 32]).cuda().float()).cpu().numpy()
                )
            print(now(), "visual", i, flush=True)
        np.save(A / "frozen.npy", np.concatenate(frozen))
        xs = [A / f"prefix-{i}.npy" for i in range(0, len(rows), 256)]
        save(
            A / "cache.json",
            dict(
                protocol=sha("inputs.sha256"),
                prefix=[str(p) for p in xs],
                hashes=stamp(
                    xs
                    + [
                        A / (n + ".npy")
                        for n in [
                            "target",
                            "observed",
                            "teacher_only",
                            "ring",
                            "frozen",
                        ]
                    ]
                    + [A / "centers.json", A / "tail_weights.pt"]
                ),
                peak_vram=torch.cuda.max_memory_allocated(),
                target_var=t.var(0).mean().item(),
            ),
        )
        for p in blocks:
            p.unlink()


if __name__ == "__main__":
    run()
