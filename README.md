<p align="center">
  <img src="assets/basisshield-banner.png" alt="BasisShield: local inference, integrity, telemetry" width="100%" />
</p>

# BasisShieldLoRA

**English** · [Русский](README.ru.md)

BasisShieldLoRA is a research project for **local inference, weight integrity checks, and request observability**. The native ShieldTorch runtime runs Qwen2 on CPU and CUDA without importing PyTorch or Transformers at inference time. The PyTorch-based BasisShieldLoRA v2 adapters remain a separate research profile.

## Start the Command Center

From the repository root, with Python 3.11 or newer:

```bash
python -m dashboard.server
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). The demo uses simulated inference, with no model download or front-end build. It shows a per-request timeline, TTFT, VRAM and a validation log. To connect a real model, follow the [Command Center guide](dashboard/README.md).

## Native inference on a GTX 1660 Ti

**Qwen2.5-1.5B-Instruct, FP16, 6 GiB VRAM**, using ShieldTorch's native CUDA backend. Manifest verification and model load took **35.65 s** in one measurement and are excluded from the table.

| Input / output tokens | TTFT, ms | End-to-end, s | Tokens/s | Peak VRAM, MiB |
| ---: | ---: | ---: | ---: | ---: |
| 26 / 16 | 330.0 | 0.589 | 27.17 | 4,213 |
| 26 / 64 | 328.6 | 1.396 | 45.83 | 4,209 |
| 256 / 32 | 1,227.5 | 1.772 | 18.06 | 4,259 |

Latency and throughput are medians of five runs after one warm-up. Throughput includes prefill; peak VRAM is sampled across the entire device, including desktop usage. The native run used the keyed vocabulary layout and shuffled prefill. [Methodology and full results](benchmarks/GTX1660Ti.md) · [Build, pack, and run on a GTX 1660 Ti](SHIELDTORCH_NATIVE.md#qwen25-15b-fp16-on-a-gtx-1660-ti-linux).

## Separate v2 profile on PyTorch

```bash
python -m venv .venv
.venv/bin/python -m pip install -c requirements/constraints-cpu-py312-linux-x86_64.txt '.[v2]'
.venv/bin/python -m experiments.v2_hash_chain.inference_cli smoke
```

This quickstart uses the tested Linux x86-64 / CPython 3.12 profile. The smoke command runs a signed synthetic CPU checkpoint without downloading a model. See [release verification](RELEASE.md) for a clean installed-wheel check, pinned CPU environment, and supported CLI inputs. The experimental benchmark is not the inference entry point.

<details>
<summary>Full v2 GPU acceptance results (196 projections)</summary>

## Full 196 Layers Acceptance

**Hardware and workload:** NVIDIA GeForce GTX 1660 Ti (6 GiB), Qwen2.5-1.5B-Instruct in FP16 on PyTorch/CUDA, with nonzero synthetic LoRA adapters at rank 8. The run covered all 196 target projections: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` in each of 28 transformer blocks.

| Metric | Measured result |
| --- | ---: |
| Model load from local cache | 10.47 s |
| Binding and tensor validation for 196 adapters | 21.73 s |
| Time to first token (TTFT), 51 input tokens | 393 ms |
| Decode speed after the first token | 4.50 tokens/s |
| End-to-end generation of 16 tokens | 3.73 s |
| Peak VRAM, PyTorch allocated / reserved | 3.72 / 3.88 GiB |
| Peak device-wide VRAM, including system usage | 4.87 / 6.00 GiB |

Generation figures are medians over three runs after one warm-up, without sampling. Repeated runs with the same valid key and seed produced identical logits and generated token IDs. Signed-artifact handling was checked separately with synthetic loader fixtures; the GPU timings do not include signature verification. These results establish functional correctness for this setup, not protection strength or production behavior under load.

</details>

## Documentation and limits

- [Native runtime](SHIELDTORCH_NATIVE.md): C++20, the `.shield` weight arena, CPU/CUDA, and trusted manifest requirements.
- [ShieldTorch Python API](SHIELDTORCH.md): Python facade, manifest verification, and role-boundary validation.
- [v2 release checks](RELEASE.md) · [MIT license](LICENSE).

This is a research prototype. Layout permutations do not encrypt memory, and syntactic role checks do not guarantee protection from semantic prompt injection. The GPU measurements report inference performance, not protection strength.
