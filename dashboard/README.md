# BasisShield Command Center

A local operations console for ShieldTorch. The single-process Python server
serves static HTML, CSS and JavaScript with no front-end build or remote assets.

## Start the demo

From the repository root with Python 3.11 or newer:

```bash
python -m dashboard.server
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). This mode uses **simulated
inference and hardware** and can exercise the role guard without a model.
It does not verify a bundle. Use `--port 0` for a free port, `--no-log` for
memory-only telemetry, and `--no-replay` to disable retained drafts.

## Run with Qwen2.5 on GTX 1660 Ti

Use the [native build and Qwen2 FP16 packing instructions](../SHIELDTORCH_NATIVE.md#qwen25-15b-fp16-on-a-gtx-1660-ti-linux)
to create a verified local bundle. In your build environment, install the
classic Tokenizers API (`python -m pip install 'tokenizers>=0.21,<1'`).
For CUDA on a 1660 Ti, build the current revision with
`CUDA_HOME=/opt/cuda SHIELDTORCH_CUDA=1 SHIELDTORCH_CUDA_ARCH=75`.
Point `TRUSTED_MANIFEST` at an independently provisioned expected manifest,
not an untrusted JSON file offered with the weights.

An operator also supplies the matching trusted tokenizer JSON and the
trusted role-template JSON. For **Qwen2.5-Instruct chat format only**, the
following makes the latter from the local trusted source files. Set
`TOKENIZER_JSON`, `SOURCE_CONFIG_JSON`, and `ROLE_TEMPLATE` first:

```bash
python - "$TOKENIZER_JSON" "$SOURCE_CONFIG_JSON" "$ROLE_TEMPLATE" <<'PY'
import json
import sys
from pathlib import Path
from tokenizers import Tokenizer

tokenizer_path, config_path, output_path = map(Path, sys.argv[1:])
metadata = json.loads(tokenizer_path.read_bytes())
config = json.loads(config_path.read_bytes())
tokenizer = Tokenizer.from_file(str(tokenizer_path))
ids = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
reserved = {token["id"] for token in metadata["added_tokens"] if token.get("special") is True}
for path in (config_path, config_path.with_name("generation_config.json")):
    if path.is_file():
        value = json.loads(path.read_bytes()).get("eos_token_id")
        if value is not None:
            reserved.update(value if isinstance(value, list) else [value])
with output_path.open("x", encoding="utf-8") as file:
    json.dump({
        "vocab_size": config["vocab_size"],
        "reserved_ids": sorted(reserved),
        "system_prefix": ids("<|im_start|>system\n"),
        "system_to_user": ids("<|im_end|>\n<|im_start|>user\n"),
        "user_to_assistant": ids("<|im_end|>\n<|im_start|>assistant\n"),
    }, file, indent=2)
PY
```

For that prepared bundle and template, the launch command is:

```bash
python -m dashboard.server --native --device cuda:0 \
  --bundle "$BUNDLE_DIR" --trusted-manifest "$TRUSTED_MANIFEST" \
  --tokenizer "$TOKENIZER_JSON" --role-template "$ROLE_TEMPLATE"
```

For a keyed vocabulary, append `--key-file "$VOCAB_KEY_FILE"`. For an
explicit shuffled prefill, append `--prefill-seed 23982` (or any uint64 seed).
Use `--device cpu` with a CPU build. The runtime does not silently fall back
from CUDA to CPU or from native to demo. The base model, tokenizer, template
and key are kept local; the application does not fetch models from the Hub.
For real Qwen2.5 on a 6 GiB card, start with short prompts and modest output
limits.

## What the console reports

- The manifest span measures startup verification and **Run Self-Check**;
  normal inference reuses the already verified live model. A recheck failure
  blocks requests until a fresh valid startup. Demo self-check skips manifest
  verification. Native self-check separately records role framing and
  deterministic greedy outputs on a small built-in prompt.
- Role validation is on the original separate fields. A trigger range, when
  identifiable, is a half-open offset in Unicode code points. `strip` only
  removes reserved input token IDs after structural text checks; it does not
  turn off those checks, allow role-boundary text markers or promote user
  content. The role toggle selects the local operator's own input field;
  it is not an authentication feature. It is not a general prompt-injection
  defense.
- Native prefill and decode spans are measured at execution boundaries. TTFT
  includes request overhead through the first token selection, not browser
  delivery. The browser receives the answer after generation; SSE streams
  trace events, not partial output tokens. Missing measurements remain null.
- Native VRAM readings are sampled whole-device usage (not an exact allocator
  peak). The packed arena and inferred KV size are estimates and may not
  include workspaces, other processes, or all weights; CPU has no GPU sample.
- The service listens only on IPv4 loopback; do not expose it through a
  reverse proxy or shared port. Local processes on the host are trusted; this is
  not a multi-user authentication boundary. Mutating API calls require same-origin checks
  and a process token. Recent drafts are kept only in the local process
  (up to 128, 30-minute eligibility) for replay/edit; turn them off with
  `--no-replay`. The current browser can still display text entered and
  answers received in that tab.
- The bounded in-memory event ring and optional rotating JSONL at
  `logs/telemetry.jsonl` contain UUIDs, status, timings, counts, and numerical
  trigger offsets, never prompt/output text, token sequences, keys, or bundle
  paths. The export is the current process's safe ring, not an unrestricted
  read of disk logs. The journal distinguishes a disabled disk sink
  from a degraded disk sink; live telemetry can continue in either case. Visual alarms are optional; sound needs an explicit
  browser gesture and can be muted.

## Checked on hardware

On a GTX 1660 Ti with the local Qwen2.5-1.5B-Instruct FP16 arena, the
native console ran with keyed vocabulary and shuffled prefill, without
PyTorch or Transformers. One short request returned `323`; its trace
reported 37 input tokens, 4 output tokens, 401 ms TTFT and a sampled
device-wide peak of about 4,128 MiB. This is a functional smoke, not a
performance benchmark. Inference, SSE, Replay, a known blocked delimiter,
metadata-only JSONL and all three native self-check stages were verified.

[Design rationale and component conventions](DESIGN.md).
