"""Loads Laya for training and testing: everything on the GPU except the word table, which stays on the CPU at half precision."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import laya
from laya.common import build_sequence, collate_items

ORIGINAL = Path(__file__).resolve().parent / "laya-multilingual"  # download it here, see the README
LAYERS = (8, 11, 14)  # what the app reads

class Words(nn.Module):
    """The word table on the CPU (half precision, never trained): saves 0.8 GB on the GPU."""
    def __init__(self, table, device):
        super().__init__(); self.table = [table.half().cpu()]; self.device = device
    def forward(self, ids):
        return self.table[0][ids.cpu()].float().to(self.device)

def load(folder=ORIGINAL, device="mps"):
    agent = laya.load(str(folder), device="cpu")
    m = agent.model.float()
    emb = m.encoder.embeddings.tok_embeddings
    m.encoder.embeddings.tok_embeddings = Words(emb.weight.data, device)
    m.to(device)
    for p in m.parameters(): p.requires_grad_(False)
    return m, agent.tok

def text_items(tok, texts):
    return [{"ids": [tok.cls_token_id, *tok(t, add_special_tokens=False)["input_ids"][:200], tok.sep_token_id], "markers": [0], "qtype": 0} for t in texts]

def grams(t):
    s = " " + " ".join(t.lower().split()) + " "; g = {s[i:i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)}; return g
def closest(text, pool, n):
    """The examples whose letters are most like the text's, each cut to 60 letters."""
    q = grams(text); return sorted(pool, key=lambda e: -len(q & (g := grams(e))) / (len(q) * len(g)) ** .5)[:n]
def with_examples(options, shown):
    """Each option with some of its examples, in the way the app writes it."""
    return {o: (d.rstrip(".") + ". Such as: " + "; ".join(e[:60].strip() for e in shown[o]) if shown.get(o) else d) for o, d in options.items()}

def question_item(tok, row, order=None):
    names = list(row["options"])
    ids, marks = build_sequence(tok, row["text"], {"t": "choice", "ins": row["question"], "crit": with_examples(row["options"], row.get("shown", {}))}, max_len=512, head_max_len=384 if row.get("shown") else 256, option_order=order)
    order = order or list(range(len(names)))
    return {"ids": ids, "markers": marks, "qtype": 0, "label": order.index(names.index(row["answer"])) if "answer" in row else -1, "order": order}

def batch(tok, items, device, step=0):
    """step: the length goes up to a multiple of this. The Mac's GPU is much faster with shapes that it has seen before."""
    b = collate_items([[i] for i in items], tok.pad_token_id)
    if step:
        more = -b["input_ids"].shape[1] % step
        b["input_ids"] = torch.nn.functional.pad(b["input_ids"], (0, more), value=tok.pad_token_id); b["attention_mask"] = torch.nn.functional.pad(b["attention_mask"], (0, more), value=0)
        if b["marker_pos"].shape[1] > 1: b["marker_pos"], b["marker_mask"] = (torch.nn.functional.pad(b[k], (0, max(0, 8 - b[k].shape[1]))) for k in ("marker_pos", "marker_mask"))
    return {k: v.to(device) for k, v in b.items() if torch.is_tensor(v)}

def layers(model, b):
    """(texts, 3, 768): the mean over a text's tokens after layers 8, 11 and 14, as in the app."""
    enc = model.encoder
    mask = b["attention_mask"].clone().float(); n = b["attention_mask"].sum(1)
    mask[:, 0] = 0; mask[torch.arange(len(mask), device=mask.device), n - 1] = 0
    keep, hooks = {}, []
    class Enough(Exception): pass
    for i in LAYERS:
        def hook(_, __, out, i=i):
            keep[i] = out[0] if isinstance(out, tuple) else out
            if i == LAYERS[-1]: raise Enough
        hooks.append(enc.layers[i - 1].register_forward_hook(hook))
    try: enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
    except Enough: pass
    finally: [h.remove() for h in hooks]
    return torch.stack([(keep[i] * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1) for i in LAYERS], 1)

def answer(model, b):
    return model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], marker_pos=b["marker_pos"], marker_mask=b["marker_mask"], qtype=b["qtype"])[0]

def answers(model, tok, rows, size=24, device="mps"):
    """Laya's own answer (probabilities, in the order of the options) for each row."""
    items = [question_item(tok, r) for r in rows]; out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(items[i]["ids"]))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(order), size):
            part = order[s:s + size]
            z = answer(model, batch(tok, [items[i] for i in part], device)).softmax(-1).cpu().numpy()
            for i, p in zip(part, z): out[i] = p[: len(rows[i]["options"])]
    return out
