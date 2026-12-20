# Native CUDA benchmark on the GTX 1660 Ti

**Model:** Qwen2.5-1.5B-Instruct, FP16 in the native `.shield` runtime.
**GPU:** NVIDIA GeForce GTX 1660 Ti (6,144 MiB), driver 615.71.09.
**Measured revision:** [`7254229`](https://github.com/bogar-cloud/BasisShieldLoRA/commit/7254229bf2f811943f240a7cd5b295192a8d8542).

| Input / output tokens | TTFT, ms | Prefill, ms | Decode, ms | Total, ms | Tokens/s | Peak device VRAM, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 / 16 | 330.0 | 329.5 | 260.4 | 588.8 | 27.17 | 4,213 |
| 26 / 64 | 328.6 | 328.0 | 1,066.2 | 1,396.5 | 45.83 | 4,209 |
| 256 / 32 | 1,227.5 | 1,226.7 | 564.2 | 1,772.2 | 18.06 | 4,259 |

## Method

- Native CUDA, no PyTorch or Transformers imports. Keyed vocabulary layout and shuffled prefill (seed 23982). Deterministic greedy decoding with EOS ignored to keep each output budget fixed. Emitted token IDs agreed across repetitions within each row.
- One warm-up and five timed repetitions per row. Timing and throughput columns are independent medians, so phase medians need not sum to the total median. TTFT and total start at native generation; tokens/s uses the full wall time, including prefill.
- Peak VRAM is the highest device-wide sample across timed runs at 50 ms intervals. It includes desktop usage and is not an allocator peak. Manifest verification and model loading took 35.65 s once and are excluded from generation metrics.
- These results are not directly comparable to the PyTorch v2 benchmark: the runtime, workloads, and throughput definitions differ.

See the [native Linux setup and CUDA commands](../SHIELDTORCH_NATIVE.md#qwen25-15b-fp16-on-a-gtx-1660-ti-linux) for the corresponding model and runtime. These timings do not measure protection strength.
