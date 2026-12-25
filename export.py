"""Adds the trained part to Laya's weights and writes a complete folder in Laya's own form (half precision, same names), which
the app and the laya package can open.  export.py <run> <step> <folder>"""
import json, shutil, sys, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
ROOT = Path(__file__).resolve().parent; ORIGINAL = ROOT / "laya-multilingual"
def main(run, step, folder):
    folder = Path(folder); assert folder.resolve() != ORIGINAL.resolve()
    shutil.copytree(ORIGINAL, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("model.safetensors", ".cache", "README.md"))
    t = torch.load(ROOT / "runs" / run / f"step{step}.pt", weights_only=True); out, meta, changed = {}, None, 0
    with safe_open(ORIGINAL / "model.safetensors", "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            w = f.get_tensor(k); base = k.removesuffix(".weight")
            if base + ".a" in t: w = (w.float() + t[base + ".b"].float() @ t[base + ".a"].float()).to(w.dtype); changed += 1
            elif k in t: w = t[k].to(w.dtype); changed += 1
            out[k] = w.contiguous()
    save_file(out, folder / "model.safetensors", metadata=meta); print("changed", changed, "of", len(out), "tensors ->", folder)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3])
