# ShieldTorch native CPU prototype

The Linux C++20 extension `shieldtorch._core` uses pybind11 and OpenSSL
libcrypto. It provides streaming bundle size and SHA-256 verification,
structural role checks, a host `TokenStepContext`, a flat tensor arena,
and FP32 `fused_shield_linear` and `fused_shield_rmsnorm` kernels. The
explicit native inference profile uses NumPy buffers and does not import
or fall back to PyTorch or Transformers. The older compatibility facade
and its converter mode remain separate.

## Install and verify on Linux

Use Python 3.11 or newer, a C++20 toolchain, OpenSSL development headers
and binutils (`strip`, `readelf`). From the repository root in an isolated
environment:

```bash
python -m pip install '.[v2,pack]' pytest setuptools 'pybind11>=2.13.6,<4'
python setup.py build_ext --inplace
readelf -S shieldtorch/_core*.so
SHIELDTORCH_REQUIRE_NATIVE=1 python -m pytest -q tests/test_shieldtorch*.py
```

Release uses `-O3` and a stripped shared object. The in-place build is
for tests run from the source checkout. To verify an installed wheel with
no PyTorch runtime, build the wheel and install it without its legacy
distribution dependencies in a fresh environment where NumPy is installed:

```bash
work=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$work" .
python -m venv "$work/venv"
"$work/venv/bin/python" -m pip install numpy
"$work/venv/bin/python" -m pip install --no-deps "$work"/*.whl
(cd "$work" && "$work/venv/bin/python" -I - <<'PY'
import importlib
import sys
import numpy as np

core = importlib.import_module("shieldtorch._core")
x = np.array([[1.0, 2.0]], dtype=np.float32)
w = np.array([[2.0, 3.0]], dtype=np.float32)
np.testing.assert_array_equal(core.fused_shield_linear(x, w), [[8.0]])
assert "torch" not in sys.modules and "transformers" not in sys.modules
print("native CPU FP32 smoke passed")
PY
)
```

Use a separate source tree when building an ASan/UBSan variant. The
following runs from the committed candidate, using the active environment
with NumPy, pytest and pybind11 (`python -m pip install 'pybind11>=2.13.6,<4'`):

```bash
work=$(mktemp -d)
git archive HEAD | tar -x -C "$work"
(
  cd "$work"
  SHIELDTORCH_SANITIZE=1 python setup.py build_ext --inplace
  LD_PRELOAD="$(gcc -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)" \
    ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
    SHIELDTORCH_REQUIRE_NATIVE=1 python -m pytest -q \
    tests/test_shieldtorch_native_core.py tests/test_shieldtorch_native_steps.py \
    tests/test_shieldtorch_native_basis.py
)
```

The leak detector is disabled for this instrumented-extension test under
an unsanitized Python. Do not mix the Release and sanitizer build trees.

## Pack weights and verify the bundle

Install the `[pack]` extra for Safetensors. The reproducible CPU profile
accepts dense FP16/FP32 Safetensors, and an operator-trusted tensor-only
PyTorch `.bin` with the explicit `--trusted-bin` flag. The latter needs
PyTorch **only in the offline packer** and uses `weights_only=True`.
The arena format is always little-endian FP32. Source tensor names are
sorted for slot assignment, but names are not stored in the arena or its
index.

```bash
python scripts/pack_weights.py weights.safetensors \
  --output bundle/weights.shield --manifest bundle/arena.json
```

`weights.shield` is only contiguous tensor bytes, with no embedded layer
names or headers. The external `arena.json` contains the exact file size
and SHA-256 plus a table of numeric slots, offsets, sizes, dtypes and
shapes. The compiled loader verifies the file and table before yielding
read-only views. The packer exclusively creates both output files in the
same directory; it does not overwrite existing outputs.

For explicitly selected linear weights, the optional
`--linear TENSOR --basis-key-file FILE --basis-source-sha256 HEX` profile
uses the same channel permutation and orthogonal basis on the incoming
activations and packed weights to preserve the linear result within FP32
tolerance. The key is operator-provided raw bytes (32–4096) in a private
file. The digest is the **trusted pre-pack source manifest** digest, not
the digest of the resulting arena. Keys are not serialized into the
arena/index. The format and change of basis are **not encryption**.

For serving, authorize the complete release separately. A `BundleGate`
uses a trusted `BundleManifest` or verifies one against the operator's
detached Ed25519 signature and trusted public key. Include the arena, its
index, the model config and generated code. Keep the staged bundle on an
operator-controlled, read-only snapshot. An unsigned manifest found next
to the weights does not establish their authenticity. The role guard
validates structure; it does not authenticate a caller's system text or
guarantee protection from semantic prompt injection.

## Supported native conversion

`port_to_shieldtorch.py --native` is a static converter for explicit
`build_model(bundle)` and `handle_prompt(context, ...)` hooks. It rewrites
the supported local HF-style constructor to `NativeCausalLM` and selected
`nn.Linear` / `nn.RMSNorm` names to the native NumPy-weight constructors.
The model's `.generate()` then dispatches to the native CPU profile, not
Transformer code. Conversion does not execute the source or the output.
Importing the generated file later runs ordinary Python; it is not a
sandbox. Unsupported imports, constructor shapes and architectures are
rejected instead of silently falling back to PyTorch.

This command on a GTX 1660 Ti **workstation** exercises CPU FP32, not the
GPU. It stages a tiny local model; no pretrained downloads or model files
are required. Use the environment with the installed checkout and
`[pack]` above:

```bash
work=$(mktemp -d)
mkdir "$work/bundle"
cp -r shieldtorch "$work/bundle/"
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

root = Path(sys.argv[1])
save_file({
    "00.embedding": np.array([[1, 0], [0, 2], [1, 1]], dtype=np.float32),
    "01.norm": np.array([1, 1], dtype=np.float32),
    "02.head": np.array([[0, 0], [2, 0], [0, 2]], dtype=np.float32),
}, str(root / "model.safetensors"))
(root / "bundle" / "native_config.json").write_text(json.dumps({
    "schema_version": 1,
    "architecture": "shieldtorch-linear-causal-v1",
    "arena_manifest": "arena.json",
    "embedding_slot": 0,
    "layers": [
        {"op": "rmsnorm", "weight_slot": 1, "eps": 1e-5},
        {"op": "linear", "weight_slot": 2, "bias_slot": None},
    ],
}), encoding="utf-8")
PY
python scripts/pack_weights.py "$work/model.safetensors" \
  --output "$work/bundle/weights.shield" --manifest "$work/bundle/arena.json"
cat > "$work/model.py" <<'PY'
from transformers import AutoModelForCausalLM

def build_model(bundle):
    return AutoModelForCausalLM.from_pretrained(bundle, config="native_config.json")

def handle_prompt(context, model, input_ids):
    return context.user_text, model.generate(input_ids, max_new_tokens=3)
PY
python scripts/port_to_shieldtorch.py "$work/model.py" --native \
  --bundle-root "$work/bundle" --output "$work/bundle/generated.py" \
  --manifest "$work/bundle/bundle.json"
python - "$work/bundle" <<'PY'
import importlib.util
import sys
from pathlib import Path
import numpy as np
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest

root = Path(sys.argv[1])
# Trusted here because these are the local fixtures we just generated.
gate = BundleGate(root, BundleManifest.from_bytes((root / "bundle.json").read_bytes()))
verified = gate.verify()
spec = importlib.util.spec_from_file_location("ported_model", verified.path("generated.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.build_model(bundle_gate=gate)
_, output = module.handle_prompt(
    model, np.array([[0]], dtype=np.int64),
    system_text="Reply briefly.", user_text="Hello.",
)
assert gate.ready and output.tolist() == [[0, 1, 2, 1]]
assert "torch" not in sys.modules and "transformers" not in sys.modules
print("native CPU verified generation passed", output.tolist())
PY
```

The supported graph is an explicit embedding, Linear/RMSNorm stack, and
greedy token-ID generator. It is not a general HF/PyTorch graph compiler,
does not implement Qwen attention or caching, and has no CUDA kernels.
See [SHIELDTORCH.md](SHIELDTORCH.md#gtx-1660-ti-follow-up-smoke) for a
separate CUDA smoke of the older ordinary PyTorch facade.
