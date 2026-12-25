"""The mean of two sets of weights.   mix.py <folder a> <folder b> <new folder>"""
import shutil, sys
from pathlib import Path
from safetensors.torch import load_file, save_file
from safetensors import safe_open
a, b, out = map(Path, sys.argv[1:4]); shutil.copytree(a, out, dirs_exist_ok=True); (out / "decide.json").unlink(missing_ok=True)
A, B = load_file(a / "model.safetensors"), load_file(b / "model.safetensors"); assert A.keys() == B.keys()
with safe_open(a / "model.safetensors", "pt") as f: meta = f.metadata()
save_file({k: ((A[k].double() + B[k].double()) / 2).to(A[k].dtype) if A[k].is_floating_point() else A[k] for k in A}, out / "model.safetensors", metadata=meta)
print("mean of", a, "and", b, "->", out)
