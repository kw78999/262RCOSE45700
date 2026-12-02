"""ResNet50 plugin (example): torchvision resnet50 BF16 + shared real-image inputs.

Follows the interface in plugins/__init__.py. NOTE: the existing /root/Resnet Phase_2
measurements used synthetic torch.randn inputs and a bn-folded model variant; this
plugin uses the stock torchvision model and the common REAL images, so its numbers are
not directly comparable with those runs. NOT yet validated on the NPU under the bench
pipeline — run one smoke case before trusting numbers.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_inputs  # noqa: E402


def prepare(batch, cfg):
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval().to(dtype=torch.bfloat16)
    x, meta = image_inputs.load_images(batch)
    meta = dict(model='torchvision.models.resnet50', weights='ResNet50_Weights.IMAGENET1K_V2',
                **meta)
    return dict(model=model, inputs=x, call=lambda runner, t: runner(t), meta=meta)


def to_cpu(raw_output):
    return raw_output.detach().to('cpu', non_blocking=False).float()


def check(cpu, batch):
    import torch
    m = dict(shape=list(cpu.shape), nan_count=int(torch.isnan(cpu).sum()),
             inf_count=int(torch.isinf(cpu).sum()))
    if m['shape'] != [batch, 1000] or m['nan_count'] or m['inf_count']:
        raise RuntimeError('Invalid ResNet output: ' + str(m))
    return m
