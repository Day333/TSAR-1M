"""Modules of the grounded model: new token rows, the vision tap and the mask decoder."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn


class NewTokens(nn.Module):
    """Rows of the new tokens, initialised to the mean embedding."""

    def __init__(self, model, ids):
        super().__init__()
        emb = model.get_input_embeddings()
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        self.rows = nn.Parameter(emb.weight[:min(ids)].float().mean(0, keepdim=True).repeat(len(ids), 1).detach().clone())
        self.hidden = None
        self.handles = [emb.register_forward_hook(self._embed),
                        model.get_output_embeddings().register_forward_hook(self._logits)]

    def _embed(self, module, inputs, out):
        ids = inputs[0]
        hit = torch.isin(ids, self.ids)
        if not hit.any():
            return None
        which = (ids[..., None] == self.ids).float().argmax(-1)
        return torch.where(hit[..., None], self.rows[which].to(out.dtype), out)

    def _logits(self, module, inputs, out):
        self.hidden = inputs[0]
        new = inputs[0] @ self.rows.to(inputs[0].dtype).T
        return out.index_copy(-1, self.ids, new.to(out.dtype))

    def merge(self, model):
        """Write the rows into the model (input and output side), for saving a plain checkpoint."""
        with torch.no_grad():
            for layer in {id(m): m for m in (model.get_input_embeddings(), model.get_output_embeddings())}.values():
                layer.weight[self.ids] = self.rows.to(layer.weight.dtype)


class VisionTap:
    """Keeps the last patch features (before the merger) of the vision tower: (all patches, dim), processor order."""

    def __init__(self, model):
        visual = next(m for name, m in model.named_modules() if name.endswith("visual"))
        self.dim = visual.config.hidden_size
        self.feats = None
        visual.register_forward_hook(self._keep)

    def _keep(self, module, inputs, out):
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        self.feats = h.detach()

    def split(self, grid_thw):
        sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
        return list(torch.split(self.feats, sizes))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)

    def forward(self, x):
        return self.layer(x)


class SeriesEncoder(nn.Module):
    """(C, T) values -> (C, T, d): attention over time within a channel, then over channels at a time step."""

    def __init__(self, d=256, layers=4, heads=4, max_len=512):
        super().__init__()
        self.inp = nn.Linear(2, d)
        self.time = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])

    def forward(self, x):
        ok = torch.isfinite(x)
        z = torch.where(ok, x, torch.zeros_like(x))
        n = ok.sum(1, keepdim=True).clamp(min=1)
        mean = z.sum(1, keepdim=True) / n
        std = (torch.where(ok, (z - mean) ** 2, torch.zeros_like(z)).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-6)
        z = torch.where(ok, ((z - mean) / std).clamp(-10, 10), torch.zeros_like(z))
        h = self.inp(torch.stack([z, ok.float()], -1)) + self.time.weight[: x.shape[1]]
        for i, block in enumerate(self.blocks):
            h = block(h) if i % 2 == 0 else block(h.transpose(0, 1)).transpose(0, 1)
        return h


class ImagePool(nn.Module):
    """Patch features moved onto the series axes with the geometry of each image (geometry.assign)."""

    def __init__(self, dv, d, names):
        super().__init__()
        self.proj = nn.ModuleDict({n: nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, d)) for n in names})

    def forward(self, feats, shares, channels, length):
        """feats: {image: (patches, dv)}; shares: {image: (time share or None, channel share or None)}."""
        out = 0.0
        for name, v in feats.items():
            a, b = shares[name]
            for share, n, axis in ((a, length, 0), (b, channels, 1)):
                if share is None:
                    continue
                w = share.sum(0)
                pooled = self.proj[name]((share.T @ v.float()) / w.clamp(min=1e-6)[:, None]) * (w > 0)[:, None]
                out = out + (pooled[None] if axis == 0 else pooled[:, None])
        return out


class Decoder(nn.Module):
    def __init__(self, d=256, layers=2, heads=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True,
                                                                norm_first=True) for _ in range(layers)])
        self.back = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.mask_q, self.mask_f = nn.Linear(d, d), nn.Linear(d, d)
        self.chan_q, self.chan_f = nn.Linear(d, d), nn.Linear(d, d)
        self.exist = nn.Linear(d, 1)

    def forward(self, q, h):
        """q: (K, d) queries; h: (C, T, d) -> time logits (K, T), channel logits (K, C), existence logits (K,)."""
        channels, length, d = h.shape
        mem = h.reshape(1, channels * length, d)
        q = q[None]
        for layer in self.layers:
            q = layer(q, mem)
        mem = self.norm(mem + self.back(mem, q, q, need_weights=False)[0])
        h = mem.reshape(channels, length, d)
        q = q[0]
        time = self.mask_q(q) @ self.mask_f(h.mean(0)).T / d ** 0.5
        chan = self.chan_q(q) @ self.chan_f(h.mean(1)).T / d ** 0.5
        return time, chan, self.exist(q)[:, 0]


class Grounding(nn.Module):
    def __init__(self, images, dv, hidden=0, d=256, k=4):
        super().__init__()
        self.k, self.d = k, d
        self.encoder = SeriesEncoder(d)
        self.pool = ImagePool(dv, d, images) if images else None
        self.learned = nn.Parameter(torch.randn(k, d) * 0.02)
        self.from_hidden = nn.Sequential(nn.Linear(hidden, d), nn.GELU(), nn.Linear(d, k * d)) if hidden else None
        self.decoder = Decoder(d)

    def features(self, x, feats=None, shares=None):
        h = self.encoder(x)
        if self.pool is not None and feats:
            h = h + self.pool(feats, shares, x.shape[0], x.shape[1])
        return h

    def queries(self, hidden=None):
        """K queries of one [LOC] (hidden: its final hidden state), or the learned ones."""
        if hidden is None or self.from_hidden is None:
            return self.learned
        return self.learned + self.from_hidden(hidden.float()).reshape(self.k, self.d)


def dice(logits, target):
    p = torch.sigmoid(logits)
    return 1 - (2 * (p * target).sum(-1) + 1) / (p.sum(-1) + target.sum(-1) + 1)


def seg_masks(segs, length, device):
    m = torch.zeros(len(segs), length, device=device)
    for i, (lo, hi) in enumerate(segs):
        m[i, lo:hi + 1] = 1
    return m


def loss(out, segs, chans=None):
    time, chan, exist = out
    k, length = time.shape
    segs = segs[:k]
    target = torch.zeros(k, device=time.device)
    total = time.new_zeros(())
    if segs:
        m = seg_masks(segs, length, time.device)
        with torch.no_grad():
            bce = F.binary_cross_entropy_with_logits(time[:, None].expand(-1, len(segs), -1),
                                                     m[None].expand(k, -1, -1), reduction="none").mean(-1)
            cost = bce + dice(time[:, None].expand(-1, len(segs), -1), m[None].expand(k, -1, -1))
        qi, gi = linear_sum_assignment(cost.float().cpu().numpy())
        qi, gi = torch.as_tensor(qi, device=time.device), torch.as_tensor(gi, device=time.device)
        total = total + F.binary_cross_entropy_with_logits(time[qi], m[gi]) + dice(time[qi], m[gi]).mean()
        target[qi] = 1
        if chans is not None and chans.sum() > 0:
            total = total + 0.5 * F.binary_cross_entropy_with_logits(chan[qi].max(0).values, chans)
    return total + 0.5 * F.binary_cross_entropy_with_logits(exist, target)


def predict(out, threshold=0.5, at_least_one=True):
    time, chan, exist = (o.float() for o in out)
    keep = torch.sigmoid(exist) > threshold
    if not keep.any():
        if not at_least_one:
            return [], []
        keep[exist.argmax()] = True
    mask = (torch.sigmoid(time[keep]) > 0.5).any(0)
    channels = (torch.sigmoid(chan[keep]).max(0).values > 0.5)
    return np.flatnonzero(mask.cpu().numpy()).tolist(), np.flatnonzero(channels.cpu().numpy()).tolist()
