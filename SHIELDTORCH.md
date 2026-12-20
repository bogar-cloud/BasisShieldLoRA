# ShieldTorch engineering prototype

Install from this repository with `python -m pip install .`. The `[v2]` extra
also installs NumPy and Cryptography for the existing v2 adapters and
detached signature verification: `python -m pip install '.[v2]'`.

```python
import shieldtorch as torch
import shieldtorch.nn as nn

x = torch.ones(1, 2)
layer = nn.Linear(2, 1)
print(layer(x))
```

Standard operations, `nn.Linear`, `nn.RMSNorm` where available in the
underlying PyTorch, and `nn.functional` are unchanged PyTorch objects.
`nn.ShieldedLinear` and `nn.ShieldedRMSNorm` are explicit opt-in wrappers of
the existing v2 classes, not silent replacements. This prototype does not
claim compatibility with all PyTorch import paths or arbitrary HF models.

## Independent runtime components

- `shieldtorch.manifest.BundleManifest` records a versioned inventory of
  relative paths, `exact_byte_size` and full-file SHA-256. Verification
  checks all listed files and can compare the inventory against a separate
  operator-supplied list of required paths.
- `shieldtorch.bundle.BundleGate` verifies the inventory before it runs a
  model initializer. A missing file raises `FileNotFoundError`; a mismatch
  raises an explicit bundle validation error. An error prevents that gate
  from publishing `ready`. The direct constructor requires a **trusted**
  manifest from the deployment. For external delivery, use
  `BundleGate.from_signed(root, manifest_bytes, signature, public_key)`
  with a detached Ed25519 signature and the operator's separately trusted
  raw public key. An unsigned manifest found beside files does not
  authenticate them. Use a stable, read-only snapshot for serving; this
  library does not freeze files or sandbox model code.
- `shieldtorch.neurosymbolic.RoleBoundaryGuard.validate(system_text,
  user_text)` takes the two inputs separately and returns a typed,
  immutable context. The deployment supplies the trusted system string,
  never the untrusted request. Reserved role delimiters and disallowed
  controls raise an explicit error. This is a syntactic check, not a
  guarantee against semantic prompt injection.
- `shieldtorch.steps.TokenStepContext(step=0)` is an immutable host
  counter. In a generation loop assign `step = step.advance()` once per
  generated token. It does not read tensors or synchronize the GPU.
  Neither this counter nor the manifest or role validator changes the
  model logits.

## Convert a supported model script

The converter supports trusted Python scripts with two explicit,
undecorated synchronous top-level entry points:

```python
import torch
import torch.nn as nn

def build_model(bundle):
    model = nn.Linear(2, 1, bias=False)
    state = torch.load(bundle.path("model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()

def handle_prompt(context):
    return context.system_text, context.user_text
```

Stage `shieldtorch/` with its Python modules, the configuration files, and
all model shards as regular files under your explicitly selected bundle
root. Materialize files from symlink-based caches first. Both output paths
are new files inside that root. For example, with `original.py` containing
the code above, `bundle/config.json` present, and `bundle/model.pt` supplied
by your trusted release process:

```bash
python scripts/port_to_shieldtorch.py original.py \
  --bundle-root bundle --output bundle/model_ported.py \
  --manifest bundle/bundle-manifest.json
```

In an installed wheel, use `python -m shieldtorch.porting.cli` with the same
arguments. `--init-name` and `--prompt-name` select alternative hook names.
Paths are relative to the command's current directory. Destination
directories must already exist. Conversion compiles the result for syntax
validation but does not execute the input or output. The AST rewrite may
change formatting and lose comments. Direct imports of `torch`, `torch.nn`
and `torch.nn.functional` are rewritten; unsupported explicit deeper
PyTorch module imports and ambiguous hooks are rejected, not silently
partially ported.

The generated module and staged dependencies are included in the manifest;
the manifest itself is not. The converter does not sign it. Review emitted
code and deploy it only from a trusted source. Loading the generated Python
module executes its top-level statements like any other Python import; the
entry-point decorators do not sandbox or protect arbitrary import-time
operations.

A local development example, assuming the manifest is provided by the
operator from a trusted build step:

```python
import importlib.util
from pathlib import Path

from shieldtorch.bundle import BundleGate
from shieldtorch.manifest import BundleManifest

root = Path("bundle")
manifest = BundleManifest.from_bytes((root / "bundle-manifest.json").read_bytes())
gate = BundleGate(root, manifest)
bundle = gate.verify()
assert not gate.ready
spec = importlib.util.spec_from_file_location("ported_model", bundle.path("model_ported.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.build_model(bundle_gate=gate)
assert gate.ready
system_text, user_text = module.handle_prompt(
    system_text="Answer in one sentence.",
    user_text="What is a tensor?",
)
```

For a signed deployment, construct the gate with `BundleGate.from_signed`
instead. Do not grant trust to a manifest read from an unverified mutable
bundle just because there is a matching digest.

## GTX 1660 Ti follow-up smoke

Use a CUDA-enabled PyTorch build that works with the local NVIDIA driver.
With ShieldTorch installed in that environment, the following verifies the
ordinary façade path on CUDA without fetching a model:

```bash
python - <<'PY'
import shieldtorch as torch
import shieldtorch.nn as nn

assert torch.cuda.is_available(), "CUDA-enabled PyTorch and an NVIDIA driver are required"
layer = nn.Linear(4, 2, device="cuda", dtype=torch.float16).eval()
x = torch.ones((1, 4), device="cuda", dtype=torch.float16)
with torch.no_grad():
    a, b = layer(x), layer(x)
assert a.is_cuda and torch.equal(a, b)
torch.cuda.synchronize()
print(torch.cuda.get_device_name(), a.shape, a.dtype)
PY
```

This command is a future GPU smoke, not a reported GPU result or a model
benchmark. See [RELEASE.md](RELEASE.md) for the existing v2 verification scope.
