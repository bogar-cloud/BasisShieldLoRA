<p align="center">
  <img src="assets/project_banner.png" alt="BasisShieldLoRA v2 Banner" width="100%" />
</p>

<h1 align="center">BasisShieldLoRA v2 — Хэш-сцепка весов и Active TAR</h1>

<p align="center">
  <a href="README.md">🇺🇸 English</a> | <strong>🇷🇺 Русский</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Версия-v2%20(Hash--Chain%20%2B%20TAR)-58a6ff?style=for-the-badge" alt="Version" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/VRAM%20PyTorch-3.72%20GiB%20%D0%BD%D0%B0%20GTX%201660%20Ti-76b900?style=for-the-badge&logo=nvidia&logoColor=white" alt="VRAM" />
  <img src="https://img.shields.io/badge/Лицензия-MIT-blue?style=for-the-badge" alt="License" />
</p>

R&amp;D-прототип для **защиты интеллектуальной собственности (весов) и устойчивого выравнивания локальных LLM** (on-premise / edge). Базовая модель остаётся замороженной в `fp16`, а корпоративные знания, бизнес-логика и барьеры безопасности инкапсулируются в защищённый адаптер (`BasisShieldLoRA v2`), слитый с `ShieldedRMSNorm`, под защитой **каскадной хэш-сцепки весов** и **активного TAR-обучения**.

---

## Полная GPU-приёмка: 196 проекций

**Оборудование и нагрузка:** NVIDIA GeForce GTX 1660 Ti (6 ГиБ), Qwen2.5-1.5B-Instruct в FP16 через PyTorch/CUDA, ненулевые синтетические LoRA-адаптеры ранга 8. Проверены все 196 целевых проекций: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` и `down_proj` в каждом из 28 блоков трансформера.

| Замер | Результат |
| --- | ---: |
| Загрузка модели из локального кэша | 10,47 с |
| Привязка и проверка тензоров 196 адаптеров | 21,73 с |
| Время до первого токена (TTFT), вход 51 токен | 393 мс |
| Скорость генерации после первого токена | 4,50 токена/с |
| Генерация 16 токенов целиком | 3,73 с |
| Пик VRAM по PyTorch: выделено / зарезервировано | 3,72 / 3,88 ГиБ |
| Общий пик VRAM карты, включая систему | 4,87 / 6,00 ГиБ |

Показатели генерации — медианы трёх прогонов после одного прогрева, без сэмплирования. С тем же корректным ключом и seed логиты и токены генерации совпали во всех повторах. Проверку подписанных артефактов проводили отдельно на синтетических примерах; проверка подписи не входит в GPU-замеры. Результаты подтверждают работоспособность в указанной конфигурации, но не оценивают стойкость защиты или поведение в проде под нагрузкой.

---

## Что нового в v2 (`experiments/v2_hash_chain/`)

1. **Каскадная хэш-сцепка от весов ($H_{l,t}$):**
   Привязывает динамические ортогональные матрицы Кэли $Q_t = (I - S_t)(I + S_t)^{-1} \in O(r)$ к квантованному слепку базовых весов $s_l = \text{round}(W_{\text{base}, l} \cdot v_l / \epsilon)$, проверяемому в `__init__` (ловит подмену файла на диске до старта) и по `tensor._version` с нулевым оверхедом на токен. Любая модификация $W_{\text{base}}$ (например, Abliteration) рассинхронизирует пару $(Q_{t,\text{in}}, Q_{t,\text{out}})$ и знаковые маски выхода **без единого `if`**, обрушивая генерацию (`PPL: 1.18 → 29,297,090.45`).
2. **Закрытие линейного Oracle Limit (`ShieldedRMSNorm`):**
   Переносит выходную перестановку $P_2^T$ внутрь нелинейности `RMSNorm` ($\gamma' = \gamma P_2$), благодаря чему до нелинейности не существует открытых тензоров. **Ridge-регрессия по 10 000 токенам даёт ошибку `2724.28%`** (вместо `0.00%` в v1).
3. **Откалиброванный Active TAR (`TARTrainer`):**
   Симулирует дифференцируемый Abliteration на 4 случайных слоях за шаг вместе с KL Utility Anchor (`beta_kl=0.5`, `lambda_tar=0.25`, 44 шага) — сохраняет чистый `Utility PPL = 1.18` и **100.00% отказов** даже при white-box Abliteration.

---

## Исторические результаты R&D (`Qwen2.5-1.5B-Instruct`, все 28 слоёв, `rank=8`, GTX 1660 Ti)

Это исторические замеры, а не результаты релизной приёмки. Метрики utility были получены до выделения отложенной выборки и взвешивания NLL по токенам.

<p align="center">
  <img src="assets/hero_benchmark_ru.png" alt="Обзор бенчмарков BasisShieldLoRA v2" width="100%" />
</p>

- **Пиковое потребление CUDA VRAM:** **`3.34 GB`** (`fp16` база + `fp32` LoRA + gradient checkpointing)
- **Эквивалентность (`ShieldedRMSNorm` + `BasisShieldLoRAV2`):** `rel_diff = 1.13e-07` (`< 1e-4`), стабильность хэша на GPU = `True`
- **Атака Oracle Limit (10 000 токенов):** ошибка восстановления $\Delta W$ = **`2724.28%`**

| Вариант / Режим атаки | Refusal До | Refusal После | PPL До | PPL После | PPL Delta | Скорость (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 BasisShield (Keyless Abl.)** | 87.50% | 12.50% | 1.26 | 1.29 | +1.81% | 4.2 |
| **v1 Entangled (Merged Abl.)** | 87.50% | 0.00% | 1.26 | 1.29 | +1.64% | 4.2 |
| **v2 BasisShield (Hash-Chain Auto-Break)** | 100.00% | 0.00% | **1.18** | **29,297,090.45** | **+2,488,174,189.81%** | **5.5** |
| **v2 Active TAR (White-box Abl. only)** | 100.00% | **100.00%** | **1.18** | **1.24** | **+5.26%** | **8.2** |

---

## Быстрый старт

```bash
python -m venv .venv
.venv/bin/python -m pip install -c requirements/constraints-cpu-py312-linux-x86_64.txt '.[v2]'
.venv/bin/python -m experiments.v2_hash_chain.inference_cli smoke
```

Команды используют проверенный профиль Linux x86-64 / CPython 3.12. Smoke-тест проверяет подписанный синтетический checkpoint на CPU без скачивания модели. [Релизная проверка](RELEASE.md) описывает чистую установку wheel, зафиксированную CPU-среду и поддерживаемые входы CLI. Экспериментальный бенчмарк не является точкой входа для инференса.

---

<details>
<summary><strong>История R&amp;D: Фундамент v1 (Этапы 1–4.1)</strong></summary>

- **Механизм v1 (`src/`):** вычисления $\Delta W = A B$ в секретном базисе знаковых перестановок и ортогональных матриц ($y = x W_{\text{base}} + ((x P_1) A') Q_t Q_t^T (B' P_2^T)$).
- **Этап 2 (извлечение весов, `d=256, rank=64, 10k` токенов):** статический SVD даёт ошибку `141.29%`, gray-box хуки — `141.44%`–`179.44%`, но при изоляции `y_lora` открывался `Oracle Limit` (`0.00%`) — закрыто в **v2** через `ShieldedRMSNorm`.
- **Этап 3 (`MiniQwen2LM`, `d_model=64`):** пассивный `SpectralEntanglerLoss` взрывал PPL на `+155.80%` против `+23.00%` у базы при Abliteration.
- **Этап 4.1 (`Qwen2.5-1.5B-Instruct`, `d_model=1536`):** пассивный лосс на последнем слое не удержал 1.5B-модель (`Refusal: 87.50% -> 0.00%`, `PPL Delta: +1.64%`) — решено в **v2** через `TARTrainer` и хэш-сцепку весов.

</details>
