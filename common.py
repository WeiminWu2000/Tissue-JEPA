from pathlib import Path
import json, hashlib, time, os
import numpy as np

A = Path("artifacts")
R = Path("results")
seeds = [17, 42, 73]
A.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)
labels = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for x in iter(lambda: f.read(8388608), b""):
            h.update(x)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    p = Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(
        json.dumps(d, default=lambda x: x.tolist(), allow_nan=False, indent=1) + "\n"
    )
    t.replace(p)


def stamp(files):
    return {str(f): sha(f) for f in files}


def check(files):
    for f, h in files.items():
        if sha(f) != h:
            raise ValueError("Hash mismatch " + f)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
