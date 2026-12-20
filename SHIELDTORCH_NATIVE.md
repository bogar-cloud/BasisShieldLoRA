# ShieldTorch native inference

The C++20 extension `shieldtorch._core` uses pybind11 and provides
streaming bundle size and SHA-256 verification, structural role checks,
host-side `TokenStepContext`, a flat tensor arena and native numerical
operators. It uses OpenSSL libcrypto on Linux and Windows CNG (BCrypt)
on Windows. The legacy linear graph runs on CPU. The Qwen2 graph has a
CPU reference backend and an optional CUDA backend that keeps weights,
activations and the KV cache on the GPU. Both graphs take NumPy inputs
and neither imports nor falls back to PyTorch or Transformers. The
older PyTorch compatibility facade and its converter mode are separate.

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
  SHIELDTORCH_CUDA=0 SHIELDTORCH_SANITIZE=1 python setup.py build_ext --inplace
  LD_PRELOAD="$(gcc -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)" \
    ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
    SHIELDTORCH_REQUIRE_NATIVE=1 python -m pytest -q tests/test_shieldtorch*.py
)
```

The leak detector is disabled for this instrumented-extension test under
an unsanitized Python. Do not mix the Release and sanitizer build trees.

## Build and smoke-test on Windows

Use x64 CPython 3.11 or newer and Visual Studio 2022 Build Tools with
**Desktop development with C++** (MSVC and a Windows SDK). Run from the
repo root in an x64 Developer PowerShell:

```powershell
py -3.12 -m venv .venv-native
$python = ".\.venv-native\Scripts\python.exe"
& $python -m pip install setuptools wheel 'pybind11>=2.13.6,<4' numpy pytest safetensors ml-dtypes
$env:SHIELDTORCH_CUDA = '0'
$env:SHIELDTORCH_SANITIZE = '0'
& $python setup.py build_ext --inplace --force
$env:SHIELDTORCH_REQUIRE_NATIVE = '1'
& $python -m pytest -q tests/test_shieldtorch_native_core.py tests/test_shieldtorch_qwen_roundtrip.py
```

This targets MSVC `/O2` and the system BCrypt library for SHA-256 and
HMAC-SHA-256; it does not require OpenSSL, `strip` or `readelf`. The
combined ASan/UBSan profile is Linux-only. The checkout smoke commands
above are for the unkeyed profile. The optional key-file packing CLI
still requires POSIX file permissions.

If building CUDA on Windows, use an NVIDIA toolkit compatible with the
installed MSVC toolset. Set `CUDA_HOME` if the installer did not set
`CUDA_PATH`. Set `SHIELDTORCH_CUDA_DLL_DIR` to the **absolute** trusted
toolkit directory that contains its CUDA DLLs (`bin` or `bin\x64`,
depending on the toolkit). Then, in the same shell:

```powershell
$env:SHIELDTORCH_CUDA = '1'
$env:SHIELDTORCH_CUDA_ARCH = '75'
& $python setup.py build_ext --inplace --force
& $python -c "from shieldtorch import _core; assert _core.cuda_available(0) and _core.CudaQwen2"
$env:SHIELDTORCH_REQUIRE_CUDA = '1'
& $python -m pytest -q tests/test_shieldtorch_qwen_cuda.py
```

Windows build and test commands are provided for reproduction. The GTX
1660 Ti measurements below are Linux results, not Windows validation.

## Pack weights and verify the bundle

Install the `[pack]` extra for Safetensors. The reproducible CPU profile
accepts dense BF16/FP16/FP32 Safetensors, and an operator-trusted tensor-only
PyTorch `.bin` with the explicit `--trusted-bin` flag. The latter needs
PyTorch **only in the offline packer** and uses `weights_only=True`. Arena
elements are little-endian FP32 by default, or FP16 with `--dtype float16`.
Source tensor names are sorted for slot assignment, but names are not
stored in the arena or its index.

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
activations and packed weights to preserve the linear result within the
tolerance of the chosen storage dtype. FP16 storage rounds weights.
The key is operator-provided raw bytes (32–4096) in a private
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

Use `TokenStepContext.new_session()` (or its native counterpart) for an
independent host-side generation context. It starts at step zero with a
fresh 32-byte nonce from the OS random source. Advancing or rewinding the
same context preserves its nonce, and neither operation synchronizes a GPU.
The nonce is a session identifier, not a credential or replay protection
by itself. It does not change model outputs or replace manifest validation.

## Supported native conversion

`port_to_shieldtorch.py --native` is a static converter for explicit
`build_model(bundle)` and `handle_prompt(context, ...)` hooks. It rewrites
the supported local HF-style constructor to `NativeCausalLM` and selected
`nn.Linear` / `nn.RMSNorm` names to the native NumPy-weight constructors.
The model's `.generate()` dispatches to the native implementation for
the verified graph, not Transformer code. Conversion does not execute
the source or the output.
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

This example uses `shieldtorch-linear-causal-v1`, the CPU-only graph for
explicit embedding, Linear/RMSNorm and greedy token-ID generation. It is
not a general HF/PyTorch graph compiler. See
[SHIELDTORCH.md](SHIELDTORCH.md#gtx-1660-ti-follow-up-smoke) for a
separate CUDA smoke of the older PyTorch facade.

## Qwen2.5-1.5B FP16 on a GTX 1660 Ti (Linux)

These commands use an existing local **Qwen2.5-1.5B-Instruct** Safetensors
snapshot. The packer and runtime never download a model. The setup commands
below install Python dependencies into an isolated environment, not into
the system. Set `CUDA_HOME` to your toolkit directory; `/opt/cuda` is the
path on the GTX 1660 Ti development workstation. The card targets `sm_75`.
You need the CUDA toolkit (nvcc, CUDA Runtime and cuBLAS), a compatible
NVIDIA driver, and the Linux build tools listed above.

Run from the root of your checkout:

```bash
python3 -m venv .venv-qwen2
source .venv-qwen2/bin/activate
python -m pip install setuptools wheel 'pybind11>=2.13.6,<4' \
  'numpy>=1.26' 'safetensors>=0.6.2' 'ml-dtypes>=0.5.3'

export CUDA_HOME=/opt/cuda
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi --query-gpu=name,memory.total --format=csv
SHIELDTORCH_CUDA=1 SHIELDTORCH_CUDA_ARCH=75 \
  python setup.py build_ext --inplace --force

python - <<'PY'
import sys
from shieldtorch import _core

if not hasattr(_core, "CudaQwen2") or not _core.cuda_available(0):
    raise SystemExit("Native Qwen2 CUDA graph or device 0 is not available")
assert "torch" not in sys.modules and "transformers" not in sys.modules
print("Native Qwen2 CUDA graph is available on device 0")
PY
```

If the model is already cached, these commands locate and pack the local
snapshot. For another trusted local copy, set `SOURCE_SNAPSHOT` directly
to the directory containing `config.json` and the Safetensors file(s).
The bundle destination must not exist, and needs space for a second copy
of the weights. BF16 Safetensors sources are converted to FP16 offline
without PyTorch; `ml-dtypes` supports reading the source dtype.

```bash
HF_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
QWEN_CACHE="$HF_CACHE/models--Qwen--Qwen2.5-1.5B-Instruct"
SOURCE_SNAPSHOT="$QWEN_CACHE/snapshots/$(cat "$QWEN_CACHE/refs/main")"
test -r "$SOURCE_SNAPSHOT/config.json" || { echo "Missing local Qwen2 snapshot" >&2; exit 1; }
# Use disk-backed scratch space; the FP16 arena is about 3.1 GB.
WORK_DIR=$(mktemp -d /var/tmp/shield-qwen2.XXXXXXXX)
BUNDLE_DIR="$WORK_DIR/qwen2-fp16"
PACK_SOURCE="$SOURCE_SNAPSHOT"
# Qwen2.5-1.5B uses a single shard. Some HF caches deduplicate it via
# a second symlink. Stage only resolved files from this trusted cache
# as regular files, rather than weakening the packer's path checks.
if test -L "$SOURCE_SNAPSHOT/model.safetensors"; then
  CACHE_ROOT=$(realpath -e -- "$HF_CACHE")
  PACK_SOURCE="$WORK_DIR/qwen2-source"
  mkdir "$PACK_SOURCE"
  for name in config.json generation_config.json model.safetensors; do
    if test "$name" = generation_config.json && ! test -e "$SOURCE_SNAPSHOT/$name"; then
      continue
    fi
    src=$(realpath -e -- "$SOURCE_SNAPSHOT/$name") || exit 1
    case "$src" in "$CACHE_ROOT/"*) ;; *) echo "File resolves outside the trusted HF cache" >&2; exit 1 ;; esac
    test -f "$src" || exit 1
    ln -- "$src" "$PACK_SOURCE/$name" 2>/dev/null ||
      cp --reflink=auto -- "$src" "$PACK_SOURCE/$name" || exit 1
  done
fi
python scripts/pack_qwen2.py "$PACK_SOURCE" --output "$BUNDLE_DIR" --dtype float16

# Use this copy because it came from the local packing operation just above.
TRUSTED_MANIFEST="$WORK_DIR/trusted-qwen2-manifest.json"
cp "$BUNDLE_DIR/bundle_manifest.json" "$TRUSTED_MANIFEST"
python -m shieldtorch.run_qwen2 "$BUNDLE_DIR" --trusted-manifest "$TRUSTED_MANIFEST" \
  --device cuda:0 --input-ids '[151644,872,198,9707,151645,198,151644,77091,198]' \
  --max-new-tokens 8
```

The four output files are `weights.shield`, `arena.json`,
`native_config.json` and `bundle_manifest.json`. With operator-trusted
`--input-ids`, the CLI prints the complete sequence (`token_ids`) and the
generated IDs (`new_token_ids`).
It checks the bundle against the explicitly supplied manifest before
loading the model. In deployment, provision the manifest separately
through a trusted channel or use the signed-manifest API above. Never
infer trust in an independently supplied bundle from a neighboring JSON
file. The CLI works on integer IDs. Treat `--input-ids` as an already
framed, operator-trusted prompt; it does not run role checks. For untrusted
payloads, use the [token-ID role boundary](#token-id-role-boundary) below.

For a CPU-only build, omit `CUDA_HOME` and use
`SHIELDTORCH_CUDA=0 python setup.py build_ext --inplace --force`, then
pass `--device cpu`. A request for CUDA with a CPU build or an unavailable
device fails clearly rather than running silently on the CPU. When
installing a wheel for native inference without PyTorch, use `--no-deps`
as shown above, install the needed NumPy and offline packing dependencies
explicitly, and run from outside the source checkout. The installed
packer is also available as `python -m shieldtorch.pack_qwen2`.

### Text prompt with the local tokenizer

For this specific Instruct snapshot, use `tokenizers` (not Transformers)
to read its trusted, local `tokenizer.json`. Validate the separate text
fields before adding the application-controlled chat markers. This uses
the same bundle and manifest as the token-ID smoke:

```bash
python -m pip install tokenizers
python - "$SOURCE_SNAPSHOT" "$BUNDLE_DIR" "$TRUSTED_MANIFEST" <<'PY'
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest
from shieldtorch.native_model import NativeCausalLM
from shieldtorch.neurosymbolic import RoleBoundaryGuard

snapshot, root, trusted_path = map(Path, sys.argv[1:])
manifest = BundleManifest.from_bytes(trusted_path.read_bytes())
gate = BundleGate(root, manifest)
model = gate.initialize(lambda verified: NativeCausalLM.from_pretrained(verified, device="cuda:0"))
ctx = RoleBoundaryGuard.validate("Reply briefly.", "What is 17 times 19?")
prompt = (
    f"<|im_start|>system\n{ctx.system_text}<|im_end|>\n"
    f"<|im_start|>user\n{ctx.user_text}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
ids = np.array([tokenizer.encode(prompt, add_special_tokens=False).ids], dtype=np.int64)
out = model.generate(ids, max_new_tokens=8, do_sample=False)
assert gate.ready and "torch" not in sys.modules and "transformers" not in sys.modules
print("Prompt IDs:", ids[0].tolist())
print(tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
PY
```

The tokenizer file is read separately from the packed arena and must be
trusted as part of the original snapshot. The guard checks text structure;
it does not authenticate the supplied system text or assess user intent.

### Token-ID role boundary

For serving, tokenize the system instructions and user payload **separately**,
without adding special tokens or interpreting either field as chat markup.
The application is the only source of system IDs and the
`TokenRoleTemplate`; do not accept either from the user. The template is a
JSON object with these fields:

| Field | Operator-supplied value |
|---|---|
| `vocab_size` | Exact Qwen2 model vocabulary size |
| `system_prefix` | Token IDs opening the system turn |
| `system_to_user` | Token IDs closing the system turn and opening the user turn |
| `user_to_assistant` | Token IDs closing the user turn and opening the assistant turn |
| `reserved_ids` | All special and structural IDs for the trusted tokenizer/model, including every EOS ID |

Build the framing ID sequences offline from the model's trusted chat
template and the matching tokenizer. Include all special-token entries
from the trusted tokenizer metadata and model configuration, and any
other configured structural IDs, not just those in the three framing
sequences. For example, inventory the entries marked `special` in the
Qwen tokenizer's `added_tokens` and check its configured BOS, EOS and PAD
IDs. Each framing sequence must contain at least one configured reserved
ID. Pin the tokenizer and template together; matching vocabulary sizes
alone do not establish that the models and templates correspond.

`RoleBoundaryGuard.build_token_ids(system_ids, user_ids, template=...,
policy=..., max_tokens=...)` returns one prompt in the tokenizer's original
ID space, assembled in native code. `reject` refuses user payloads containing
configured reserved IDs; `strip` removes only those IDs and preserves all
other tokens in order. Invalid IDs and reserved IDs in the system payload
are rejected in either mode. Pass the resulting IDs directly to generation,
without decoding or retokenizing the assembled prompt. The CLI reserves
space for generation when enforcing the context limit:

```bash
python -m shieldtorch.run_qwen2 "$BUNDLE_DIR" --trusted-manifest "$TRUSTED_MANIFEST" \
  --device cuda:0 --trusted-role-template "$TRUSTED_ROLE_TEMPLATE" \
  --system-ids "$SYSTEM_IDS_JSON" --user-ids "$USER_IDS_JSON" \
  --role-policy reject --max-new-tokens 8
```

`SYSTEM_IDS_JSON` and `USER_IDS_JSON` are separately encoded flat JSON
integer arrays. With `--user-ids`, CLI output includes only `new_token_ids`;
it does not echo the assembled prompt or system IDs. The guard enforces
the configured boundary at the token-ID
level; it does not authenticate the supplied system content or make an
unmodified model ignore instructions in user text. It is not a
prompt-injection guarantee or an implementation of the training in
[StruQ](https://www.usenix.org/conference/usenixsecurity25/presentation/chen-sizhe)
or [SecAlign](https://arxiv.org/abs/2410.05451).

### Optional Qwen2 vocabulary and prefill layouts

The vocabulary layout `τ` moves the physical FP16 or FP32 rows of the
embedding and LM head while retaining the public tokenizer vocabulary.
Tied weights keep a single shared tensor slot. Keep an independently
trusted, complete manifest of the staged **source** files, including all
weight shards and the relevant model/tokenizer metadata. Verify it and
hash its canonical `BundleManifest.to_bytes()` encoding, not the output
bundle manifest. The packer uses the supplied lowercase digest as a
layout input; it does not authenticate the source on the operator's behalf.

Use a high-entropy private raw key file (32–4,096 bytes, owned by the
operator with mode `0600` on POSIX). Keep it outside both the source and
output bundles. The same key is required to load the keyed bundle; a
missing or wrong key is rejected. If using the optional projection basis
as well, both layouts must use the same operator key.

```bash
SOURCE_SHA256=$(python - "$PACK_SOURCE" "$TRUSTED_SOURCE_MANIFEST" <<'PYCODE'
import hashlib
import sys
from pathlib import Path
from shieldtorch.manifest import BundleManifest

snapshot, trusted = map(Path, sys.argv[1:])
manifest = BundleManifest.from_bytes(trusted.read_bytes())
manifest.verify(snapshot)
print(hashlib.sha256(manifest.to_bytes()).hexdigest())
PYCODE
) || exit 1
python scripts/pack_weights.py qwen2 "$PACK_SOURCE" --output "$KEYED_BUNDLE" \
  --dtype float16 --vocab-key-file "$VOCAB_KEY_FILE" --vocab-source-sha256 "$SOURCE_SHA256"
```

Use a separately trusted manifest for the keyed output just as for the
plain bundle. Choose `--dtype float32` when FP32 storage is needed. The
bundle records layout metadata and a key-confirmation tag, not the key.
Row permutation is a storage layout, **not encryption or memory
confidentiality**.

An optional `--prefill-seed` (an unsigned 64-bit integer) selects a
deterministic per-call layout `π` on CPU or CUDA. In prefill, prompt and
KV rows can move, but RoPE uses the original position, and attention
excludes keys whose original position is later than the query's. Decode
continues from the unchanged logical prefix. Public input/output token IDs,
logit columns and prompt positions remain in their original order. Compare
logits within numeric tolerance rather than assuming universal bitwise
equality across precisions or backends. Omit the seed to keep default
prefill ordering; previously packed plain bundles still work.

```bash
python -m shieldtorch.run_qwen2 "$KEYED_BUNDLE" --trusted-manifest "$TRUSTED_KEYED_MANIFEST" \
  --device cuda:0 --key-file "$VOCAB_KEY_FILE" --prefill-seed 23982 \
  --input-ids "$PROMPT_IDS_JSON_TEXT" --max-new-tokens 8
```

Here `PROMPT_IDS_JSON_TEXT` is an already framed, trusted prompt. The same
key and seed flags can be combined with the guarded role path instead.

### Qwen2 native profile and limits

`shieldtorch-qwen2-causal-v1` runs batch size one with full causal GQA,
unscaled RoPE, SwiGLU, and per-layer FP32 KV caches. It uses prefill plus
cached greedy decoding. Output includes the prompt IDs and may end before
the requested limit if it emits a configured EOS token. Sampling,
sliding-window attention, scaled RoPE, quantized inputs, and arbitrary
Hugging Face architectures are not supported. FP16 describes weight
storage, not end-to-end FP16 computation or bit-for-bit parity with a
different runtime.

On `cuda:0`, the complete Qwen2 graph runs on the device: embeddings,
projections, RMSNorm, RoPE, causal GQA, the KV cache, SwiGLU, and greedy
token selection. The verified model weights are uploaded once.
`forward()` uploads the token IDs and returns full FP32 NumPy logits,
shaped `[1, tokens, vocabulary]`. `generate()` uploads the prompt once,
runs batched prefill, and copies back only one selected token per decode
step for the EOS check and returned NumPy IDs. Intermediate tensors do
not cross the CPU/GPU boundary within or between layers.

Weights retain their stored FP16 or FP32 dtype. FP16 projections cast
their inputs to FP16 on device and accumulate in FP32. RoPE, attention,
RMSNorm, residual and SwiGLU state, and the KV cache use FP32. Compare
logits numerically, not bit-for-bit across CPU and CUDA. The existing
optional projection basis remains supported; there is no per-token KV
rotation or lattice hash in the generation loop.

The GPU allocates a fresh cache for each call. Its size, excluding
weights and workspaces, is
`2 × layers × capacity × kv_heads × head_dim × 4 bytes`. Capacity is the
prompt length for `forward()`, or prompt length plus requested tokens
minus one for nonempty `generate()`. Consequently, asking for a large
token budget can allocate more VRAM even when EOS stops generation early.
Full `forward()` also holds logits for every prompt position, while
`generate()` needs only the last position. Start with short prompts and
modest output budgets on a 6 GiB card. The configured context window
is an upper bound, not a guarantee of available VRAM.

The native converter also accepts an explicit `Qwen2ForCausalLM` or
`AutoModelForCausalLM` import with
`from_pretrained(bundle, config="native_config.json", device="cuda:0")`
inside `build_model(bundle)`. Use the same `handle_prompt(context, ...)`
hook and guarded initialization shown for the CPU graph. Stage the three
Qwen2 model files (`weights.shield`, `arena.json`, `native_config.json`)
and the trusted runtime files in the conversion root. Generate a new
manifest that covers the rewritten module and do not stage the previous
`bundle_manifest.json` as a model input. The converter does not pack
weights or execute arbitrary Hugging Face model code.

### Historical GTX 1660 Ti smoke: hybrid backend

The prior native `sm_75` build ran cached Qwen2.5-1.5B-Instruct revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (code commit
`85c4613f20574493f144890dff3be5a0005f7b3b`) on a GTX 1660 Ti with CUDA Toolkit 13.4.92
and driver 615.71.09. Linear and RMSNorm ran on the GPU; the CPU still
handled attention and the KV cache. The locally packed FP16 arena was
3,087,428,608 bytes.
The bundle reached `ready` in 39.92 s (including verification and weight upload).
With 38 input tokens, greedy generation produced `323` for `17 × 19` in
1.15 s (three number tokens and EOS). The sampled whole-device peak was
4,353 MiB (4.25 GiB), including the desktop. Both packing and inference
ran with imports of PyTorch and Transformers blocked. This is a one-prompt
functional smoke test, not a throughput or production-load benchmark.

The previous PyTorch benchmark measures a different path.

### Historical matched GTX 1660 Ti benchmark: hybrid vs device-resident

The hybrid and GPU-resident builds used the same Qwen2.5-1.5B-Instruct
checkpoint, FP16 arena, and 26-token prompt from the text example above.
Both ran on the GTX 1660 Ti (`sm_75`, CUDA 13.4.92, driver 615.71.09,
NumPy 2.5.5) with PyTorch and Transformers imports blocked. Each build
ran one warmup and five timed calls. Times include prefill, decode, and
returning the token IDs to the host; bundle verification and loading
are timed separately.

| Generated tokens | Hybrid median | GPU-resident median | Speedup | End-to-end tokens/s (hybrid → resident) | Peak whole-card VRAM (hybrid → resident) |
|---|---:|---:|---:|---:|---:|
| 16 (fixed length, EOS ignored) | 1.508 s | 0.637 s | 2.37× | 10.61 → 25.12 | 4,267 → 4,125 MiB |
| 8 (short comparison) | 1.023 s | 0.477 s | 2.14× | 7.82 → 16.75 | 4,273 → 4,123 MiB |

The fixed-length comparison passed with identical IDs on both builds:
`[16,22,3039,220,16,24,374,220,18,17,18,13,151645,198,151643,33975]`.
Both decoded `17 times 19 is 323.` before EOS; the fixed-length run
continues after EOS. The 8-token run matched the first eight IDs on
both builds, but its checker exited 1 because it was given expected
IDs from the different historical prompt. That row records observed
token parity and timing, not a passed answer check.

VRAM is the sampled whole-card peak, including the desktop. Starting
VRAM was 845 → 847 MiB for the 16-token run (+3,422 → +3,278 MiB above
the respective starting values) and 854 → 877 MiB for the 8-token run
(+3,419 → +3,246 MiB). Verify/load took 34.62 → 33.00 s and
37.38 → 35.73 s, respectively. All nine separate CUDA functional tests
passed on the GTX.

SHA-256 provenance for these measurements:

- Trusted manifest: `c26b774f624d2c5c6fc07e1a4117d241af120b45ed1eeb8b86491ca56f230811`
- Hybrid native binary: `4df6f78133b3d01a71d8035207dd08458afc196de2246e053513549fa7c4a4b2`
- GPU-resident native binary (built from a patched checkout): `bb5a25400e27f28aa5fb0ccc7d938181021a73334a097ffcefdd04a9643fbe26`

### Reproduce a before/after CUDA comparison

To reproduce the historical hybrid comparison, use the hybrid revision
(`1b613e0340996bc3532c9e96ae46b161a20ed065`) and the earlier device-resident
revision (`5bfdec62da3bc0283193035f080ab9f21ae60393`), in separate checkouts.
Use the same Python environment,
CUDA toolkit and `SHIELDTORCH_CUDA_ARCH=75`. Reuse the **same** local
FP16 bundle and separately trusted manifest for both builds. Save the
`Prompt IDs` printed by the text example as a flat JSON array in
`$PROMPT_IDS_JSON`. The text example uses 26 input tokens with the
listed Qwen2.5 tokenizer. Pass `--expected-new-token-ids` only if you
have recorded the expected IDs for the exact prompt and checkpoint.

```bash
python scripts/benchmark_native_qwen2.py \
  --baseline-checkout "$BASELINE_CHECKOUT" --candidate-checkout "$PWD" \
  --bundle "$BUNDLE_DIR" --trusted-manifest "$TRUSTED_MANIFEST" \
  --input-ids-file "$PROMPT_IDS_JSON" \
  --gpu 0 --max-new-tokens 8 --warmup 1 --repeats 5
```

The runner uses separate processes pinned to the same physical GPU. It
measures end-to-end generation (including prefill), reports verify/load
time separately, and samples whole-device VRAM with `nvidia-smi`
(including desktop usage, not allocator accounting). It blocks imports
of PyTorch and Transformers. Compare medians only when both builds
return the same token IDs, and do not use the historical single
1.15 s sample as a speedup denominator. To measure a longer fixed
workload independently, use `--ignore-eos --max-new-tokens 16` and omit
`--expected-new-token-ids`. This runner does not measure TTFT or
isolated decode throughput.

To run the tiny-model acceptance tests and fail if CUDA is unavailable:

```bash
SHIELDTORCH_REQUIRE_NATIVE=1 SHIELDTORCH_REQUIRE_CUDA=1 \
  python -m pytest -q tests/test_shieldtorch_qwen_cuda.py
```

### Compare the optional layouts with a plain CUDA baseline

Pack a plain and a keyed FP16 bundle from the same trusted model snapshot
and supply each bundle with its own trusted manifest. Build the two
checkouts with the same CUDA toolkit, flags, and Python environment. Use
`5bfdec62da3bc0283193035f080ab9f21ae60393` for the plain device-resident
baseline, not the hybrid revision. Start with the same flat JSON token
array for both runs; the benchmark does not include tokenizer or role
assembly time.

```bash
python scripts/benchmark_native_qwen2.py \
  --baseline-checkout "$BASELINE_CHECKOUT" --candidate-checkout "$PWD" \
  --bundle "$BUNDLE_DIR" --trusted-manifest "$TRUSTED_MANIFEST" \
  --candidate-bundle "$KEYED_BUNDLE" --candidate-trusted-manifest "$TRUSTED_KEYED_MANIFEST" \
  --candidate-key-file "$VOCAB_KEY_FILE" --candidate-prefill-seed 23982 \
  --input-ids-file "$PROMPT_IDS_JSON" --gpu 0 --ignore-eos --max-new-tokens 16 \
  --warmup 1 --repeats 5
```

Compare the two sets of generated token IDs as well as end-to-end time,
tokens/s and sampled peak VRAM. The fixed-token run continues after EOS
so both builds do the same amount of work; EOS is still honored in normal
generation. The report includes each trusted manifest's digest but not
the key file or its contents.

### Matched GTX 1660 Ti results: plain CUDA vs optional layouts

This comparison used Qwen2.5-1.5B-Instruct snapshot
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Both 3,087,428,608-byte
FP16 arenas were packed from the same verified source files. The plain
device-resident baseline was `5bfdec62da3bc0283193035f080ab9f21ae60393`;
the candidate used the keyed vocabulary layout and prefill seed 23982.
The native role assembly reproduced the same 26 input IDs for both runs.
Each build ran one warmup and five timed calls with a fixed budget of
16 generated tokens, ignoring EOS. Both used the device-resident CUDA
path on the GTX 1660 Ti (`sm_75`, CUDA 13.4.92, driver 615.71.09,
NumPy 2.5.5) with PyTorch and Transformers imports blocked.

| Metric | Plain CUDA | Keyed vocabulary + shuffled prefill |
|---|---:|---:|
| Median generation time, including prefill | 0.504141 s | 0.505273 s |
| End-to-end generation rate | 31.74 tokens/s | 31.67 tokens/s |
| Sampled whole-device peak VRAM | 4,131 MiB | 4,134 MiB |
| Starting VRAM | 837 MiB | 867 MiB |
| Peak minus starting VRAM | 3,294 MiB | 3,267 MiB |
| Verify/load, one sample | 32.107 s | 37.283 s |

Generated IDs were identical:
`[16,22,3039,220,16,24,374,220,18,17,18,13,151645,198,151643,33975]`.
The short-run generation medians differed by about 1.1 ms. The
whole-device peaks include the desktop; subtracting the starting value is
not allocator accounting. This single-prompt smoke does not establish
performance for longer contexts. The CPU Release and ASan/UBSan runs
each passed 754 tests with 15 CUDA-only skips.

SHA-256 provenance for the timed runs:

- Trusted pre-pack source manifest: `9819aec28016ea4f23f7eb4aa388069cb4c35333fcdad6f3fe9848300f83f41a`
- Plain bundle's trusted manifest: `c26b774f624d2c5c6fc07e1a4117d241af120b45ed1eeb8b86491ca56f230811`
- Keyed bundle's trusted manifest: `e62ae6d8ca62ef8b84cf5d6923c34e3cc2d272baed15a879ba059fb51a57babf`
- Plain timed native binary: `5a9ced353a82801bda391175a30df55f7db86ce5ab6b6fbaac5bd9be8b182882`
- Keyed timed native binary: `7e493add2c3b8676ba600fe9dce515844d99f49e4ab53332b16b909abaab2b67`

The timed candidate predates the final CPU-side C++ vocabulary-owner
change. The CUDA translation units are identical, but the timed binary
hash above is not a hash of the final candidate.

The final native binary was built and tested separately on the GTX. The
focused acceptance suite passed 61 checks, including 15 requiring
CUDA. CUDA Compute Sanitizer memcheck passed three combined-layout
and tie-break cases with zero reported errors. Its native binary SHA-256 was
`24d1964ea6671a8af70f14ab42a0c46a20799d614bcec4806f69992eda273603`.
The two packed graph configs matched apart from the keyed bundle's
`vocab_layout` metadata, whose source digest matched the trusted
pre-pack manifest. The baseline's tracked files matched its commit;
the benchmark's dirty marker reflected only the untracked built
extension.

## Local Command Center

Run `python -m dashboard.server` for a dependency-free local demo, or
see the [Command Center guide](dashboard/README.md) to start the same
console with a verified native Qwen2 FP16 bundle on CPU or CUDA.
