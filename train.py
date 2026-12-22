"""Section-wise cross-fitting and matched residual training."""

from common import *
from features import development, inputs, weights, conditional
from metrics import metrics
from sklearn.linear_model import LogisticRegression
from model import torch, F, Model, pretrained

ROOT = A / "crossfit"
ROOT.mkdir(exist_ok=True)


def dump(p, d):
    tmp = p.with_suffix(".partial")
    torch.save(d, tmp)
    tmp.replace(p)


def digest(d):
    h = hashlib.sha256()
    for k, v in d.items():
        h.update(k.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_inputs(inference=False):
    cache = read(A / "cache.json")
    assert cache["protocol"] == sha("inputs.sha256")
    check(
        {
            k: v
            for k, v in cache["hashes"].items()
            if not inference or Path(k).name not in ("target.npy", "teacher_only.npy")
        }
    )
    x = torch.cat([torch.from_numpy(np.load(f)).cuda() for f in cache["prefix"]])
    return x, torch.from_numpy(np.load(A / "ring.npy")).cuda()


def prepare():
    cfg = dict(weight=32, counts=True)
    path = ROOT / "protocol.json"
    if not path.exists():
        rows, ix, y, tr, _ = development()
        sections = np.array([rows[i]["section"] for i in ix])
        p = np.zeros((len(ix), 7))
        seen = np.zeros(len(ix), int)
        folds = []
        for section in [*np.unique(sections[tr]), None]:
            hold = (tr & (sections == section)) if section else ~tr
            train = tr & ~hold
            assert set(sections[train]).isdisjoint(sections[hold])
            v, r, g = inputs(ix, train)
            z = np.c_[0.1 * v, 0.25 * r, g]
            pair = train & np.isin(y, [1, 2])

            def model(mask, power):
                m = LogisticRegression(max_iter=2000, tol=1e-5, C=1).fit(
                    z[mask], y[mask], sample_weight=weights(y[mask], power)
                )
                assert m.n_iter_.max() < 2000
                return m

            main, binary = model(train, 0.5), model(pair, 1.0)
            np.testing.assert_array_equal(main.classes_, np.arange(7))
            np.testing.assert_array_equal(binary.classes_, [1, 2])
            p[hold] = conditional(
                main.predict_proba(z[hold]), binary.predict_proba(z[hold])
            )
            seen[hold] += 1
            folds.append(
                dict(
                    fit=sorted(set(sections[train])),
                    predict=sorted(set(sections[hold])),
                    n=int(hold.sum()),
                )
            )
        assert len(folds) == 7 and np.all(seen == 1) and np.all(p > 0)
        ref = metrics(y[~tr], p[~tr])
        np.savez(
            ROOT / "anchor.npz",
            indices=ix,
            logp=np.log(p).astype("f"),
            W=main.coef_,
            b=main.intercept_,
            U=binary.coef_,
            c=binary.intercept_,
        )
        save(
            path,
            dict(
                utc=now(),
                anchor=ref,
                training=metrics(y[tr], p[tr]),
                threshold=ref["macro"],
                settings=cfg,
                seeds=seeds,
                folds=folds,
                hashes=stamp(
                    [
                        "train.py",
                        "model.py",
                        "features.py",
                        "metrics.py",
                        ROOT / "anchor.npz",
                        A / "cache.json",
                        A / "ring_counts.json",
                        A / "train_labels.json",
                        A / "val_labels.json",
                    ]
                    + [A / f"order{s}.npy" for s in seeds]
                ),
            ),
        )
    check(read(path)["hashes"])
    return read(path)["settings"]


def permutation():
    section = np.array(
        [r["section"] for r in read(A / "centers.json") if r["split"] == "train"]
    )
    rng = np.random.default_rng(42)
    p = np.arange(len(section))
    for s in np.unique(section):
        order = rng.permutation(np.flatnonzero(section == s))
        p[order] = np.roll(order, 1)
    assert len(p) == 5413 and np.all(p != np.arange(len(p)))
    np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))
    np.testing.assert_array_equal(section, section[p])
    return p


def original():
    rows = read(A / "centers.json")
    tr, va, te = [
        np.flatnonzero([r["split"] == k for r in rows])
        for k in ["train", "val", "test"]
    ]
    y = {**read(A / "train_labels.json"), **read(A / "val_labels.json")}
    assert [rows[i]["index"] for i in tr] == read(A / "teacher_only.json")["rows"]
    t = lambda x: torch.as_tensor(x, device="cuda")
    load = lambda name: t(np.load(A / (name + ".npy")))
    return (
        rows,
        tr,
        va,
        te,
        t([y[rows[i]["id"]] for i in tr]),
        np.array([y[rows[i]["id"]] for i in va]),
        load("frozen"),
        load("ring"),
        load("ring_counts"),
        load("target"),
    )


def data(shuffle):
    rows, tr, va, te, y, yv, v, r, g, t = original()
    a = np.load(ROOT / "anchor.npz")
    ix = a["indices"]
    np.testing.assert_array_equal(ix, np.sort(np.r_[tr, va]))
    logits = g.new_zeros((len(rows), 7))
    logits[ix] = torch.as_tensor(a["logp"], device=g.device)
    sections = np.array([rows[i]["section"] for i in tr])
    t = t.clone()
    for s in np.unique(sections):
        i = np.flatnonzero(sections == s)
        t[i] = t[i] - t[i].mean(0)
        assert t[i].mean(0).abs().max() < 1e-6
    t = F.normalize(t)
    if shuffle:
        t = t[permutation()]
    return rows, tr, va, te, y, yv, v, r, torch.cat([g, logits], 1), t


def state(m):
    return {k: v for k, v in m.state_dict().items() if not k.startswith("head.pred.")}


@torch.no_grad()
def predict(m, x, r, g, idx, ri=None, vi=None):
    m.eval()
    ri = idx if ri is None else ri
    vi = idx if vi is None else vi
    out = []
    ri = torch.as_tensor(ri, device="cuda")
    vi = torch.as_tensor(vi, device="cuda")
    for j in range(0, len(idx), 64):
        k = slice(j, j + 64)
        out.append(m(x[vi[k]], r[ri[k]], g[ri[k]])[0].softmax(1))
    return torch.cat(out).cpu().numpy()


def fit(group):
    cfg = prepare()
    arms = "C" if group == "S" else "BC"
    D = ROOT / group
    D.mkdir(exist_ok=True)
    if not (D / "protocol.json").exists():
        save(
            D / "protocol.json",
            dict(group=group, hashes=stamp([ROOT / "protocol.json"])),
        )
    check(read(D / "protocol.json")["hashes"])
    print(now(), cfg, flush=True)
    fingerprint = sha(D / "protocol.json")
    rows, tr, va, _, y, yv, v, r, g, t = data(group == "S")
    x, original = load_inputs()
    assert torch.equal(original, r) and not t.requires_grad
    stats = [z[tr].mean(0) for z in (v, r, g)]
    w = y.bincount().float().rsqrt()
    w /= w.mean()
    tail = pretrained()
    base = tail.block.attn.in_proj_weight.detach().cuda()
    for s in seeds:
        orders = np.load(A / f"order{s}.npy")
        assert orders.shape == (12, len(tr)) and np.all(
            np.sort(orders, 1) == np.arange(len(tr))
        )
        order_gpu = torch.as_tensor(orders, device="cuda")
        select_gpu = torch.as_tensor(tr[orders], device="cuda")
        for arm in arms:
            tag = f"{s}{arm}"
            path = D / f"{tag}.json"
            bestpath = D / f"{tag}.best.pt"
            last = D / f"{tag}.last.pt"
            if path.exists():
                rec = read(path)
                assert rec["protocol"] == fingerprint
                check(rec["hashes"])
                continue
            torch.manual_seed(s)
            m = Model(tail, stats, arm, cfg["counts"]).cuda()
            init = digest(state(m))
            visual = [p for p in m.visual.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                [
                    dict(params=visual, lr=1e-5),
                    dict(params=m.head.parameters(), lr=0.0005),
                ],
                weight_decay=0.01,
                fused=True,
            )
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12 * 85)
            hist = []
            elapsed = 0
            peak = 0
            if last.exists():
                ck = torch.load(last, map_location="cpu", weights_only=True)
                assert ck["protocol"] == fingerprint
                m.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                sch.load_state_dict(ck["sch"])
                torch.set_rng_state(ck["cpu"])
                torch.cuda.set_rng_state(ck["gpu"])
                hist, elapsed, peak = ck["history"], ck["elapsed"], ck["peak"]
                del ck
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for e in range(len(hist), 12):
                m.train()
                logs = []
                auxgrad = 0
                for j in range(0, len(tr), 64):
                    ix = order_gpu[e, j : j + 64]
                    i = select_gpu[e, j : j + 64]
                    opt.zero_grad(set_to_none=True)
                    logits, h = m(x[i], r[i], g[i])
                    ce = F.cross_entropy(logits, y[ix], weight=w)
                    aux = ce.new_zeros(())
                    if m.head.pred is not None:
                        aux = m.head.aux(h, t[ix])
                        if j == 0:
                            auxgrad = (
                                torch.autograd.grad(
                                    aux,
                                    m.visual.block.attn.in_proj_weight,
                                    retain_graph=True,
                                )[0]
                                .norm()
                                .item()
                            )
                            assert auxgrad > 0 and t.grad is None
                    (ce + cfg["weight"] * aux).backward()
                    torch.nn.utils.clip_grad_norm_(
                        m.parameters(), 1, error_if_nonfinite=True
                    )
                    opt.step()
                    sch.step()
                    logs.append(torch.stack([ce.detach(), aux.detach()]) * len(ix))
                score = metrics(yv, predict(m, x, r, g, va))["macro"]
                ce, jj = (torch.stack(logs).sum(0) / len(tr)).tolist()
                delta = (
                    (m.visual.block.attn.in_proj_weight.detach() - base).norm().item()
                )
                assert delta > 0
                rec = dict(
                    epoch=e + 1,
                    val=score,
                    ce=ce,
                    j=jj,
                    aux_gradient=auxgrad,
                    delta=delta,
                )
                if arm in "CD":
                    with torch.no_grad():
                        i = tr[:64]
                        pred = m.head.pred(m(x[i], r[i], g[i])[1])
                        rec.update(
                            same=F.cosine_similarity(pred, t[:64]).mean().item(),
                            shuffled=F.cosine_similarity(pred, t[:64].roll(1, 0))
                            .mean()
                            .item(),
                        )
                if score > max([a["val"] for a in hist], default=-1):
                    dump(bestpath, state(m))
                hist.append(rec)
                peak = max(peak, torch.cuda.max_memory_allocated())
                dump(
                    last,
                    dict(
                        model=m.state_dict(),
                        opt=opt.state_dict(),
                        sch=sch.state_dict(),
                        cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),
                        history=hist,
                        protocol=fingerprint,
                        peak=peak,
                        elapsed=elapsed + time.perf_counter() - start,
                    ),
                )
                print(now(), tag, e + 1, score, delta, flush=True)
            save(
                path,
                dict(
                    protocol=fingerprint,
                    init=init,
                    seed=s,
                    arm=arm,
                    order=sha(A / f"order{s}.npy"),
                    epochs=hist,
                    selected=int(np.argmax([a["val"] for a in hist])) + 1,
                    updates=sch.last_epoch,
                    examples=len(tr) * len(hist),
                    peak_vram=peak,
                    elapsed_seconds=elapsed + time.perf_counter() - start,
                    trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                    hashes=stamp([bestpath, last]),
                ),
            )
            del m, opt, sch
    runs = {f"{s}{a}": read(D / f"{s}{a}.json") for s in seeds for a in arms}
    for s in seeds:
        for k in ("init", "order", "updates", "examples"):
            assert len({runs[f"{s}{a}"][k] for a in arms}) == 1
    for tag, run in runs.items():
        assert (
            run["updates"] == 1020
            and run["examples"] == 64956
            and len(run["epochs"]) == 12
        )
        assert all(
            z["delta"] > 0 and (tag[-1] in "AB" or z["aux_gradient"] > 0)
            for z in run["epochs"]
        )
        check(run["hashes"])
    save(D / "runs.json", runs)
    if not (D / "lock.json").exists():
        save(
            D / "lock.json",
            dict(
                utc=now(),
                hashes=stamp(
                    [D / "protocol.json", D / "runs.json"]
                    + [D / f"{k}.best.pt" for k in runs]
                ),
            ),
        )
    check(read(D / "lock.json")["hashes"])


if __name__ == "__main__":
    for group in ("BC", "S"):
        fit(group)
    save(
        ROOT / "candidate.json",
        dict(hashes=stamp([ROOT / g / "lock.json" for g in ("BC", "S")])),
    )
