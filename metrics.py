import numpy as np


def metrics(y, p):
    assert (
        len(y) == len(p)
        and np.all((y >= 0) & (y < 7))
        and np.isfinite(p).all()
        and np.allclose(p.sum(1), 1, atol=1e-5)
    )
    mat = np.bincount(7 * y + p.argmax(1), minlength=49).reshape(7, 7)
    support = mat.sum(1)
    f = 2 * np.diag(mat) / np.maximum(1, support + mat.sum(0))
    return dict(
        macro=float(f[support > 0].mean()), confusion=mat, support=support, f1=f
    )
