"""ResNet50 plugin: the variant validated in Resnet/Phase_1-2, on the shared real-image inputs.

Model: torchvision ResNet50 IMAGENET1K_V2 with BN folded into the convolutions and layer4 conv2
split into 128-channel output parts (`bn_folded_output_split128`, Resnet/models.py), BF16, eval.
The stock torchvision model does not run as a whole on RNGD (Resnet/Phase_1); this variant is
the same function (state SHA256 checked below).

Inputs: the 4 real images shared with ViT (image_inputs.py; B > 4 repeats them), BF16
[B,3,224,224]. The earlier /root/Resnet results used torch.randn inputs.

Eager only: on SDK 2026.4.0 some (op, shape) pairs fail to compile when Eager compiles each
ATen op alone (Resnet/Phase_2/REPORT.md 8.5). For those (PE, batch) the smallest modules that
contain a failing op run on batch slices and are concatenated (`partition_batch`): same weights
and state SHA256, sample-wise identical math. Slices are the largest size at which every op of the
sliced modules compiled in the op probe (or the whole model ran on the NPU). torch.compile always
gets the unmodified model. Plans: plugins/resnet_eager_partition.json.

The worker passes neither PE nor mode to prepare(); PE is read from furiosa.torch.get_fusion()
(set_fusion runs before prepare) and the mode from this worker's manifest entry (--run/--case).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO))          # the Resnet package of this repository
import image_inputs  # noqa: E402

VARIANT = 'bn_folded_output_split128'
EXPECTED_STATE_SHA256 = 'f4ffc8727491492e195b9c024f145293f422696cdbeed6d8c064016158753469'
PLANS = HERE / 'resnet_eager_partition.json'


def _worker_spec():
    """(mode, trial) of the running worker from its manifest entry."""
    argv = sys.argv
    if '--run' not in argv or '--case' not in argv:
        raise RuntimeError('resnet plugin needs the worker arguments --run/--case to know the mode')
    run = Path(argv[argv.index('--run') + 1])
    case = argv[argv.index('--case') + 1]
    workers = json.loads((run / 'manifest.json').read_text())['workers']
    spec = next(w for w in workers if w['case_id'] == case)
    return spec['mode'], spec['pe']


def prepare(batch, cfg):
    import furiosa.torch as ft
    from Resnet.folding import state_fingerprint
    from Resnet.models import load_model
    from Resnet.partitioning import partition_batch

    mode, spec_pe = _worker_spec()
    pe = ft.get_fusion().num_fusion
    if pe != spec_pe:
        raise RuntimeError(f'fusion {pe} differs from the manifest PE {spec_pe}')
    model = load_model(2026, bn_folded=True, output_split_channels=128)
    transform = model._benchmark_transform
    if transform['name'] != VARIANT or transform['state_sha256'] != EXPECTED_STATE_SHA256:
        raise RuntimeError(f'Unexpected ResNet variant {transform["name"]} {transform["state_sha256"]}')

    plan = None
    if mode == 'eager':
        plan = json.loads(PLANS.read_text())['plans'].get(f'pe{pe}_b{batch}')
    if plan:
        model, partition = partition_batch(model, plan['modules'], plan['chunk'], inplace=True)
        if state_fingerprint(model) != EXPECTED_STATE_SHA256:
            raise RuntimeError('Batch partitioning changed the model state')

    x, meta = image_inputs.load_images(batch)
    meta = dict(model='torchvision.models.resnet50', weights='ResNet50_Weights.IMAGENET1K_V2',
                variant=VARIANT + (f'+eager_batch_chunk{plan["chunk"]}' if plan else ''),
                state_sha256=EXPECTED_STATE_SHA256, eager_batch_partition=plan, **meta)
    return dict(model=model, inputs=x, call=lambda runner, t: runner(t), meta=meta)


def to_cpu(raw_output):
    return raw_output.detach().to('cpu', non_blocking=False).float()


def check(cpu, batch):
    import torch
    m = dict(shape=list(cpu.shape), nan_count=int(torch.isnan(cpu).sum()),
             inf_count=int(torch.isinf(cpu).sum()))
    if m['shape'] != [batch, 1000] or m['nan_count'] or m['inf_count']:
        raise RuntimeError('Invalid ResNet output: ' + str(m))
    m['top1'] = cpu.argmax(dim=1).tolist()   # ImageNet class per image (ResNet vs ViT comparison)
    return m
