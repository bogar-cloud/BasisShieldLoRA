<p align="center">
  <img src="assets/project_banner.png" alt="BasisShieldLoRA v2 Banner" width="100%" />
</p>

<h1 align="center">BasisShieldLoRA v2 — Weight-Bound Hash Chain &amp; Active TAR</h1>

<p align="center">
  <strong>🇺🇸 English</strong> | <a href="README.ru.md">🇷🇺 Русский</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v2%20(Hash--Chain%20%2B%20TAR)-58a6ff?style=for-the-badge" alt="Version" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/VRAM-3.34%20GB%20on%20GTX%201660%20Ti-76b900?style=for-the-badge&logo=nvidia&logoColor=white" alt="VRAM" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License" />
</p>

An R&amp;D prototype for **on-premise / edge LLM IP protection and tamper-resistant alignment**. The base model remains frozen in `fp16` while proprietary knowledge and safety boundaries are encapsulated in a secret-basis low-rank adapter (`BasisShieldLoRA v2`) fused with `ShieldedRMSNorm`, protected by a **weight-bound cascading hash chain** and **active TAR-style training**.

<p align="center">
  <img src="assets/hero_benchmark.png" alt="BasisShieldLoRA v2 Benchmark Overview" width="100%" />
</p>

---

## What's New in v2 (`experiments/v2_hash_chain/`)

1. **Weight-Bound Cascading Hash Chain ($H_{l,t}$):**
   Binds dynamic Cayley orthogonal matrices $Q_t = (I - S_t)(I + S_t)^{-1} \in O(r)$ to a quantized projection digest $s_l = \text{round}(W_{\text{base}, l} \cdot v_l / \epsilon)$ verified at `__init__` (catching pre-startup disk swaps) and tracked via `tensor._version` with zero per-token overhead. Any base-weight modification (e.g., Abliteration) desynchronizes $(Q_{t,\text{in}}, Q_{t,\text{out}})$ and output sign masks with **zero conditional branches**, collapsing generation (`PPL: 1.18 → 29,297,090.45`).
2. **Closing the Linear Oracle Limit (`ShieldedRMSNorm`):**
   Fuses the output permutation $P_2^T$ directly into `RMSNorm` ($\gamma' = \gamma P_2$) so no plain-basis tensor exists before the non-linearity. **10,000-token Ridge Regression yields `2724.28%` $\Delta W$ error** (up from `0.00%` in v1).
3. **Calibrated Active TAR (`TARTrainer`):**
   Simulates differentiable multi-layer Abliteration on 4 sampled layers per step alongside a KL Utility Anchor (`beta_kl=0.5`, `lambda_tar=0.25`, 44 steps) — preserving clean `Utility PPL = 1.18` and **100.00% refusal** even under white-box Abliteration.

---

## Historical R&D Results (`Qwen2.5-1.5B-Instruct`, All 28 Layers, `rank=8`, GTX 1660 Ti)

These are historical measurements, not release acceptance results. Their utility metrics predate the held-out split and token-weighted scorer.

- **Peak CUDA VRAM allocated:** **`3.34 GB`** (`fp16` frozen base + `fp32` LoRA + gradient checkpointing)
- **Unit Equivalence (`ShieldedRMSNorm` + `BasisShieldLoRAV2`):** `rel_diff = 1.13e-07` (`< 1e-4`), GPU hash stability = `True`
- **Oracle Limit Attack (10,000 tokens):** `dW rel_err = 2724.28%`

| Variant / Attack Mode | Refusal Before | Refusal After | PPL Before | PPL After | PPL Delta | Speed (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 BasisShield (Keyless Abl.)** | 87.50% | 12.50% | 1.26 | 1.29 | +1.81% | 4.2 |
| **v1 Entangled (Merged Abl.)** | 87.50% | 0.00% | 1.26 | 1.29 | +1.64% | 4.2 |
| **v2 BasisShield (Hash-Chain Auto-Break)** | 100.00% | 0.00% | **1.18** | **29,297,090.45** | **+2,488,174,189.81%** | **5.5** |
| **v2 Active TAR (White-box Abl. only)** | 100.00% | **100.00%** | **1.18** | **1.24** | **+5.26%** | **8.2** |

---

## Quickstart

```bash
python -m venv .venv
.venv/bin/python -m pip install -c requirements/constraints-cpu-py312-linux-x86_64.txt '.[v2]'
.venv/bin/python -m experiments.v2_hash_chain.inference_cli smoke
```

This quickstart uses the tested Linux x86-64 / CPython 3.12 profile. The smoke command runs a signed synthetic CPU checkpoint without downloading a model. See [release verification](RELEASE.md) for a clean installed-wheel check, pinned CPU environment, and supported CLI inputs. The experimental benchmark is not the inference entry point.

---

<details>
<summary><strong>v1 R&amp;D Foundation &amp; Benchmark History (Stages 1–4.1)</strong></summary>

### Core v1 Mechanism (`src/`)
`BasisShieldLoRA` executes $\Delta W = A B$ in a secret signed-permutation and orthogonal basis:
$$y = x W_{\text{base}} + \big((x P_1) \cdot A'\big) \cdot Q_t Q_t^T \cdot \big(B' \cdot P_2^T\big)$$
- **Stage 2 Extraction Attack (`d=256, rank=64, 10k tokens`):** Static SVD `141.29%` error, Gray-box hooks `141.44%`–`179.44%` error, but exposed the linear `Oracle Limit` (`0.00%` if `y_lora` is isolated) — solved in **v2** via `ShieldedRMSNorm`.
- **Stage 3 (`MiniQwen2LM`, `d_model=64`):** Passive `SpectralEntanglerLoss` caused `+155.80%` PPL explosion vs `+23.00%` baseline under Abliteration.
- **Stage 4.1 (`Qwen2.5-1.5B-Instruct`, `d_model=1536`):** Passive `SpectralEntanglerLoss` on `hidden_states[-1]` failed to hold at 1.5B scale (`Refusal: 87.50% -> 0.00%`, `PPL Delta: +1.64%`) — solved in **v2** via `TARTrainer` + Weight-Bound Hash Chain.

</details>

<details>
<summary><strong>Краткое резюме проекта (на русском)</strong></summary>

**BasisShieldLoRA v2 (`LLMSAFETTN`)** — R&amp;D-прототип защиты весов и выравнивания локальных LLM (3.34 GB VRAM на GTX 1660 Ti):
- **`ShieldedRMSNorm`:** встраивает обратную перестановку $P_2^T$ в нелинейность `RMSNorm`, закрывая `Oracle Limit` (ошибка Ridge-восстановления на 10 000 токенах: **`2724.28%`**).
- **Хэш-сцепка весов + пул Кэли $O(r)$:** проверяет слепок `W_base` в `__init__` и по `tensor._version`. При попытке Abliteration базовых весов `Qwen2.5-1.5B-Instruct` модель автоматически разрушается (**`PPL: 1.18 -> 29,297,090.45`**), скорость — **5.5 tok/s**.
- **Откалиброванный `TARTrainer` (с KL Utility Anchor):** удерживает **`Utility PPL = 1.18`** и сохраняет **100.00%** отказов даже при white-box Abliteration.

</details>
