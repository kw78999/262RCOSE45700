"""Shared real-image inputs for vision plugins (ResNet/ViT).

Reuses the 4 real images (01_cat / 02_coffee / 03_astronaut / 04_rocket) that the
ViT 2026-11-18 vit_scaling run preprocessed to BF16 tensors [B,3,224,224]
(inputs/b{N}_bf16.pt; batches above 4 repeat the 4 unique images). The teammate's
run directory is treated as READ-ONLY reference data; every tensor is verified
against the sha256 recorded in that run's assets.json before use.

Available batch sizes are the ones recorded in assets.json (1,4,8,16,32,64,128,...).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import read_json, tensor_hash  # noqa: E402

VIT_RUN = Path('/root/262RCOSE45700-kjm/ViT/vit_scaling/runs/20261118T081725Z-a6c274')


def available_batches(run=VIT_RUN):
    return sorted(int(k) for k in read_json(run / 'assets.json')['batches'])


def load_images(batch, run=VIT_RUN):
    """Return (tensor BF16 [batch,3,224,224] on CPU, meta dict). Hash-verified."""
    import torch
    assets = read_json(run / 'assets.json')
    entry = assets['batches'].get(str(batch))
    if entry is None:
        raise ValueError(f'batch {batch} not in {run}/assets.json; '
                         f'available: {available_batches(run)}')
    # Paths inside assets.json record the original /root/ViT tree; remap to this copy.
    path = run / 'inputs' / Path(entry['path']).name
    t = torch.load(path, map_location='cpu', weights_only=True)
    if tensor_hash(t) != entry['tensor_sha256']:
        raise RuntimeError(f'Input tensor hash mismatch for {path}')
    if list(t.shape) != [batch, 3, 224, 224] or t.dtype != torch.bfloat16:
        raise RuntimeError(f'Unexpected input {t.shape} {t.dtype}')
    meta = dict(source=str(path), tensor_sha256=entry['tensor_sha256'],
                unique_image_count=entry['unique_image_count'],
                input_ids=assets['input_ids'], dtype=str(t.dtype), shape=list(t.shape))
    return t, meta
