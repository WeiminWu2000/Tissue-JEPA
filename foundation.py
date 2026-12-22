from common import *
import torch, open_clip, ast
from torch import nn
from torch.nn import functional as F
from PIL import Image
from typing import List, Tuple, Union


def official():
    ns = dict(
        globals(),
        create_model_from_pretrained=open_clip.create_model_from_pretrained,
        get_tokenizer=open_clip.get_tokenizer,
    )
    for path in ["source/utils.py", "source/preprocess.py"]:
        tree = ast.parse(Path(path).read_text())
        tree.body = [
            x
            for x in tree.body
            if isinstance(x, ast.FunctionDef)
            and x.name
            in ["load_model", "encode_images", "encode_texts", "generate_gene_df"]
        ]
        exec(compile(tree, path, "exec"), ns)
    return ns


def load():
    funcs = official()
    with torch.serialization.safe_globals(
        [
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        model, transform, tok = funcs["load_model"]("raw/checkpoint.pt", "cpu")
        state = torch.load(
            "raw/checkpoint.pt", map_location="cpu", mmap=True, weights_only=True
        )["state_dict"]
        assert set(model.state_dict()) == set(state)
        for k, v in model.state_dict().items():
            assert torch.equal(v, state[k]), k
        audit = {
            s: sum(k.startswith(s) for k in state)
            for s in ["visual.", "text.", "text_decoder."]
        }
        audit.update(
            keys=len(state),
            params=sum(p.numel() for p in model.parameters()),
            transform=str(transform),
            token_length=tok.context_length,
        )
        print(audit, flush=True)
        save(A / "loaded.json", audit)
    del model.text_decoder
    return model.requires_grad_(False).cuda().eval(), transform, tok


class Tail(nn.Module):
    def __init__(self, v):
        super().__init__()
        assert v.pool_type == "tok" and v.transformer.batch_first
        self.block = v.transformer.resblocks[-1]
        self.pool = v.attn_pool
        self.norm = v.ln_post
        self.proj = v.proj

    def tune(self):
        self.block.requires_grad_(True)
        self.norm.requires_grad_(True)
        self.proj.requires_grad_(True)
        self.pool.requires_grad_(False)

    def forward(self, x):
        x = self.block(x.float())
        p = self.pool
        k = p.ln_k(x)
        q = p.ln_q(p.query[:1])[None].expand(len(x), -1, -1)
        z = p.attn(q, k, k, need_weights=False)[0][:, 0]
        return F.normalize((self.norm(z) @ self.proj).float(), dim=-1)


def prefix(v, x):
    x = v.conv1(x).flatten(2).transpose(1, 2)
    x = torch.cat([v.class_embedding.to(x.dtype).expand(len(x), 1, -1), x], 1)
    x = v.ln_pre(v.patch_dropout(x + v.positional_embedding.to(x.dtype)))
    for b in v.transformer.resblocks[:-1]:
        x = b(x)
    return x
