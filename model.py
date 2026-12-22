from foundation import Tail, torch, nn, F
from common import A
import copy


def pretrained():
    # Reconstruct the exact visual tail from OpenCLIP without unpickling a module.
    from open_clip.transformer import VisionTransformer

    with torch.device("meta"):
        v = VisionTransformer(
            image_size=224,
            patch_size=14,
            width=1024,
            layers=24,
            heads=16,
            mlp_ratio=4,
            output_dim=768,
            attentional_pool=True,
            attn_pooler_heads=8,
            output_tokens=True,
        )
        tail = Tail(v)
    tail.load_state_dict(
        torch.load(A / "tail_weights.pt", weights_only=True, map_location="cpu"),
        assign=True,
    )
    return tail


class Fusion(nn.Module):
    def __init__(self, stats, arm, counts=True, train=True):
        super().__init__()
        self.multi = arm in "BC"
        self.counts = counts
        for name, v in zip(["v0", "r0", "g0"], stats):
            self.register_buffer(name, v.detach().clone())
        self.shared = nn.Sequential(
            nn.Linear(1536 + 2048 * counts, 256), nn.GELU(), nn.LayerNorm(256)
        )
        self.cls = nn.Linear(256, 7)
        self.pred = nn.Linear(256, 768, bias=False) if train and arm in "CD" else None

    def forward(self, v, r, g):
        xs = [0.35 * F.normalize(v - self.v0), F.normalize(r - self.r0)]
        if self.counts:
            xs.append(F.normalize(g - self.g0))
        if not self.multi:
            xs[1:] = [torch.zeros_like(a) for a in xs[1:]]
        h = self.shared(torch.cat(xs, 1))
        return self.cls(h), h

    def aux(self, h, t):
        return (
            1 - F.cosine_similarity(self.pred(h.float()), t.detach(), eps=1e-8).mean()
        )


class TransferFusion(Fusion):
    def forward(self, v, r, g):
        if not self.multi:
            return super().forward(v, r, g)
        xs = [
            0.1 * F.normalize(v - self.v0),
            0.25 * F.normalize(r - self.r0),
            F.normalize(g - self.g0),
        ]
        h = self.shared(torch.cat(xs, 1))
        return self.cls(h), h


class Residual(TransferFusion):
    def __init__(self, stats, arm, counts=True, train=True):
        super().__init__([*stats[:2], stats[2][:2048]], arm, counts, train)
        torch.nn.init.zeros_(self.cls.weight)
        torch.nn.init.zeros_(self.cls.bias)

    def forward(self, v, r, g):
        delta, h = super().forward(v, r, g[:, :2048])
        return g[:, 2048:] + 0.1 * delta, h


class Model(nn.Module):
    def __init__(self, tail, stats, arm, counts, training=True):
        super().__init__()
        self.visual = copy.deepcopy(tail)
        self.visual.tune()
        self.head = Residual(stats, arm, counts, training)

    def forward(self, x, r, g):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = self.visual(x)
        return self.head(v.float(), r, g)
