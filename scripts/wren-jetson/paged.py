"""Batch-one Wren inference: resident byte decoder and read-only paged Core."""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wren.core import chunked_ced as ced, loop_schedule
from wren.core.chunked_byte import ChunkedByteModel, PackedMoE, streaming_decode
from wren.core.config import loop_schedule as schedule
from wren.moe import balance
from wren.pretrain import native_checkpoint


def require(condition, message):
    if not condition:
        raise ValueError(message)


def skeleton(cfg):
    # Reject features which need an alternate KV layout or a different selection rule.
    with torch.device('meta'):
        model = ChunkedByteModel({**cfg, 'dtype': 'float32'}).requires_grad_(False).eval()
    s = model.spec
    require(ced.supports_streaming(model) and s.get('local_group', 1) == 1
            and s.get('local_recurrence', {}).get('kind') == 'loop'
            and s.get('recurrence', {}).get('core') == 'loop'
            and not hasattr(model, 'local_pass_mixers') and not model.local_looping
            and not s.get('shared_blocks') and not s.get('slow_encoder')
            and not s.get('routing', {}).get('balance', '').startswith('bias'),
            'Only looped, fixed-patch, independent CED banks are supported')
    return model


@dataclass(frozen=True)
class Slice:
    offset: int
    shape: tuple
    dtype: torch.dtype

    def take(self, fd, out, index=0):
        """A whole tensor or one leading-axis expert, including short read handling."""
        if tuple(out.shape) == self.shape:
            require(index == 0, 'Whole tensor has no expert index')
        else:
            require(tuple(out.shape) == self.shape[1:] and 0 <= index < self.shape[0], 'Expert outside bank')
        require(out.is_contiguous() and out.dtype == self.dtype, 'Invalid read destination')
        view = memoryview(out.reshape(-1).view(torch.uint8).numpy())
        pos = self.offset + len(view) * index
        while view:
            got = os.preadv(fd, [view], pos)
            if not got:
                raise EOFError('Short native Wren weight read')
            view = view[got:]
            pos += got


def inspect_export(f, digest, model):
    # One integrity pass before decode, never per patch. The same read-only fd is
    # used for validation, indexing and all reads. Do not extract even a single bank.
    require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'Wrong checkpoint digest')
    weights = {}
    with zipfile.ZipFile(f) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicated archive member')
        mi = archive.getinfo('metadata.npy')
        require(mi.file_size < 8 << 20 and mi.compress_type == zipfile.ZIP_STORED, 'Invalid metadata')
        with archive.open(mi) as src:
            meta = json.loads(np.load(src, allow_pickle=False).tobytes())
        entries = meta.pop('model')
        reference = model.state_dict()
        require(entries.keys() == reference.keys(), 'Incomplete or unexpected Wren model keys')
        require(len(names) == len(entries) + 1, 'Expected a weights-only archive')
        expected = {f'tensor_{i}' for i in range(len(entries))}
        for name, entry in entries.items():
            key = entry['__array__']
            require(key in expected, 'Missing or repeated tensor ID')
            expected.remove(key)
            member = key + '.npy'
            # Wren's stored-member reader parses the numpy header, not the payload.
            mapped = native_checkpoint._zip_stored_memmap(f'/proc/self/fd/{f.fileno()}', f, archive, member)
            require(mapped is not None and mapped.flags.c_contiguous and not mapped.dtype.hasobject,
                    f'Non-contiguous or compressed member {name}')
            require(tuple(mapped.shape) == tuple(reference[name].shape), f'Wrong shape for {name}')
            if entry.get('dtype') == 'bfloat16' and mapped.dtype == np.uint16:
                dtype = torch.bfloat16
            elif 'dtype' not in entry and mapped.dtype == np.float32:
                dtype = torch.float32
            else:
                raise ValueError(f'Unsupported storage for {name}')
            weights[name] = Slice(mapped.offset, mapped.shape, dtype)
            del mapped
    return weights, meta


class SelectedExperts:
    """Shared input scratch; recurrent layers retain their last K choices on the GPU."""

    def __init__(self, fd, s, weights, device, loop_slots):
        self.fd, self.entries = fd, weights
        self.k = s['top_k']
        d, h = s['width'], s['expert_hidden']
        self.device = torch.device(device)
        self.dtype = weights['layers.0.mlp.up'].dtype
        self.expert_bytes = 3 * d * h * self.dtype.itemsize
        self.hits = self.misses = self.calls = 0
        rec = s['recurrence']
        interior = range(rec['prelude_layers'], s['layers']-rec['coda_layers'])
        self.banks = {}
        self.scratch = torch.empty((self.k, 3*d*h), dtype=self.dtype, pin_memory=self.device.type == 'cuda')
        for i in [-1, *(interior if loop_slots else ())]:
            bank = torch.empty_like(self.scratch, device=self.device)
            self.banks[i] = (bank, {})
        self.split, self.d, self.h = 2*d*h, d, h

    def fetch(self, layer, indices, dtype):
        # Copying the top-k IDs to the host waits for previous transfers on this
        # stream. Scratch has one disjoint row per selected expert until then.
        ids = indices.tolist()
        require(len(ids) == self.k, 'Only one selected prefix per call')
        self.calls += 1
        prefix = f'layers.{layer}.mlp.'
        bank, existing = self.banks.get(layer, self.banks[-1])
        keep = {e: existing[e] for e in ids if e in existing}
        used = set(keep.values())
        free = iter(i for i in range(len(ids)) if i not in used)
        self.hits += len(keep)
        existing.clear()
        for expert in ids:
            if expert in keep:
                continue
            slot = next(free)
            tmp = self.scratch[slot]
            self.entries[prefix+'up'].take(self.fd, tmp[:self.split].view(self.d,2*self.h), expert)
            self.entries[prefix+'down'].take(self.fd, tmp[self.split:].view(self.h,self.d), expert)
            bank[slot].copy_(tmp, non_blocking=True)
            keep[expert] = slot
            self.misses += 1
        order = None
        if layer in self.banks:
            existing.update(keep)
            order = torch.tensor([keep[e] for e in ids], dtype=torch.long, device=self.device)
        up = bank[:, :self.split].view(self.k, self.d, 2*self.h)
        down = bank[:, self.split:].view(self.k, self.h, self.d)
        return up.to(dtype), down.to(dtype), order

    def reset(self):
        for _, entries in self.banks.values():
            entries.clear()
        self.hits = self.misses = self.calls = 0


class ReadOnlyCore(PackedMoE):
    """Inference-only replacement of the two routed matrices, not of the router."""

    def __init__(self, source, layer, reader):
        nn.Module.__init__(self)
        require(isinstance(source, PackedMoE) and not source.balance_bias and not source.dense,
                'Expected unbiased top-k routing')
        self.router, self.shared = source.router, source.shared
        self.router_fp32, self.experts, self.top_k = source.router_fp32, source.experts, source.top_k
        self.layer = layer
        self.reader = reader

    def forward(self, x, residual=None):
        require(not self.training and not torch.is_grad_enabled() and x.device.type == self.reader.device.type,
                'Inference only')
        flat = x.reshape(-1, x.shape[-1])
        require(len(flat) == 1, 'Use incremental prefill, not batch prefill')
        selected, ids = self._router_logits(flat).float().softmax(-1).topk(self.top_k, dim=-1)
        weights = (selected / selected.sum(-1, keepdim=True)).to(flat.dtype)
        up, down, order = self.reader.fetch(self.layer, ids[0], flat.dtype)
        gate, value = torch.bmm(flat.unsqueeze(0).expand(self.top_k, -1, -1), up).chunk(2, -1)
        routed = torch.bmm(F.silu(gate)*value, down).view(1, self.top_k, -1)
        if order is not None:
            routed = routed.index_select(1, order)
        out = (routed * weights.unsqueeze(-1)).sum(1) + self.shared(flat)
        if residual is not None:
            out = out + residual.reshape_as(flat)
        # Same zero telemetry as Wren's no-grad sparse path. No training losses.
        return out.view_as(x), x.new_zeros(()), x.new_zeros(self.experts), x.new_ones(())


def load(f, digest, cfg, *, device='cuda', loop_slots=True):
    model = skeleton(cfg)
    weights, meta = inspect_export(f, digest, model)
    reader = SelectedExperts(f.fileno(), model.spec, weights, device, loop_slots)
    state = model.state_dict()
    for name, spec in weights.items():
        if name.startswith('layers.') and name.endswith(('.mlp.up', '.mlp.down')):
            require(spec.dtype == reader.dtype, 'Inconsistent expert storage')
            continue  # Meta placeholder; whole banks are never allocated.
        tensor = torch.empty(spec.shape, dtype=spec.dtype)
        spec.take(f.fileno(), tensor)
        # Place directly. Do not keep a CPU shadow on a unified-memory device.
        target = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
        state[name] = tensor.to(device=device, dtype=target)
        del tensor
    model.load_state_dict(state, strict=True, assign=True)
    for module in model.modules():
        for name, v in module.named_buffers(recurse=False):
            if v.is_meta:
                require(name == 'global_load', f'Missing buffer {name}')
                setattr(module, name, torch.full_like(v, 1/v.numel(), device=device))
    balance.restore(model, meta.get('routingState'))
    depth = loop_schedule.restore_passes(model, state=meta)
    for i, layer in enumerate(model.layers):
        layer.mlp = ReadOnlyCore(layer.mlp, i, reader)
    require(all(not p.is_meta for p in model.parameters()), 'Incomplete resident state')
    return model.requires_grad_(False).eval(), reader, depth, meta


@torch.inference_mode()
def seed(model, byte):
    """Start the native KV/temporal cache without padding a one-byte prompt to P."""
    require(0 <= byte < 256, 'Invalid byte')
    s = model.spec
    lr = s['local_recurrence']
    plan = schedule(lr, len(model.local_layers), lr.get('local_repeats', 1),
                    passes=loop_schedule.model_passes(model, 'local'))
    slots = sum(len(indices) for _, indices in plan)
    ids = torch.tensor([[byte]], dtype=torch.long, device=model.embed_tokens.weight.device)
    with ced.reference_backend(), streaming_decode():
        raw, past, *_ = model._global_raw(model._global_inputs(ids), cache=True)
        norm = model.global_norm(raw)
        kv = ced._global_kv_entries(model, norm, start_patch=0,
                                    local_rope=bool(s['ced'].get('local_rope')), p_dec=s['patch_bytes'])
        state = dict(streaming_ced=True, global_state=past, global_kv=kv, global_kv_h=None,
                     global_kv_pass=None, local_kv=[None]*slots, condition=model.condition(norm),
                     patches=1, local_length=0, tail=ids[:, :0])
        return model.advance(ids, state)


@torch.inference_mode()
def step(model, state, byte):
    require(0 <= byte < 256, 'Invalid byte')
    return model.advance(torch.tensor([byte], device=model.embed_tokens.weight.device), state)
