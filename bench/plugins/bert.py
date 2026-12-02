"""BERT plugin: SST-2 BERT exactly as BERT/vitstyle/bert_model.py (imported, not copied).

Inputs: the 16 handmade sentences, seq_len 128, padding='max_length', truncation,
int32 input_ids/token_type_ids, BF16 additive 4D mask built on CPU.
position_ids: cfg['bert_posid_int32'] (runner default True) passes an explicit int32
[1,L] tensor — the model's own int64 buffer fails to compile at fusion 2 eager
(BERT/vitstyle/runs/20261124T065313Z-748779).
"""
import sys
from pathlib import Path

VITSTYLE = Path(__file__).resolve().parents[2] / 'BERT' / 'vitstyle'
sys.path.insert(0, str(VITSTYLE))
import bert_model  # noqa: E402  (read-only reuse of the existing measurement code)


def prepare(batch, cfg):
    import torch
    posid = bool(cfg.get('bert_posid_int32', True))
    tok, model = bert_model.load_model()
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError('All parameters must be BF16')
    # sentence_offset: throughput instances cover global positions offset..offset+B-1
    # cyclically over the 16 sentences (same rule as bert_pe_throughput.py:88)
    offset = int(cfg.get('sentence_offset', 0))
    idx = [(offset + i) % len(bert_model.SENTENCES) for i in range(batch)]
    sents = [bert_model.SENTENCES[i] for i in idx]
    inp = bert_model.encode(tok, sents, posid_int32=posid)
    keys = ['input_ids', 'token_type_ids', 'attention_mask'] + (['position_ids'] if posid else [])
    inputs = {k: inp[k] for k in keys}
    meta = dict(model=bert_model.MODEL, seq_len=bert_model.SEQ_LEN, sentences=sents,
                sentence_indices=idx, posid_int32=posid, id_dtype=bert_model.ID_DTYPE,
                input_hash=bert_model.inputs_hash(inp), valid_tokens=inp['valid_tokens'],
                shapes={k: list(v.shape) for k, v in inputs.items()},
                dtypes={k: str(v.dtype) for k, v in inputs.items()})
    return dict(model=model, inputs=inputs, call=lambda runner, x: runner(**x), meta=meta)


def to_cpu(raw_output):
    return raw_output.logits.detach().to('cpu', non_blocking=False).float()


def check(cpu, batch):
    import torch
    m = dict(shape=list(cpu.shape), nan_count=int(torch.isnan(cpu).sum()),
             inf_count=int(torch.isinf(cpu).sum()),
             predictions=[bert_model.LABELS[int(i)] for i in cpu.argmax(-1)])
    if m['shape'] != [batch, 2] or m['nan_count'] or m['inf_count']:
        raise RuntimeError('Invalid BERT output: ' + str(m))
    return m
