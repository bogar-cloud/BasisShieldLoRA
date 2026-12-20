# BasisShieldLoRA: релизная проверка

Этот кандидат содержит **штатный офлайн-инференс v2 для последовательного стека линейных слоёв на CPU FP32**. CLI не скачивает модель, не обучает её и не запускает экспериментальный бенчмарк. C++20-демо остаётся отдельной FP32-реализацией обычного LoRA, а не реализацией защищённой цепочки.

## Установка и smoke-тест

Соберите wheel и установите профиль `[v2]` в отдельную среду. Для CI и приёмки используйте зафиксированную CPU-конфигурацию, описанную ниже. Не принимайте импорт из исходного checkout за проверку упаковки.

```bash
repo="$(pwd)"
python -m pip wheel --no-deps --wheel-dir dist .
wheel="$repo/dist/llmsafettn-0.1.0-py3-none-any.whl"
constraints="$repo/requirements/constraints-cpu-py312-linux-x86_64.txt"
smoke_env="$(mktemp -d)"
python -m venv "$smoke_env"
(cd /tmp && "$smoke_env/bin/python" -m pip install -c "$constraints" "${wheel}[v2]")
(cd /tmp && "$smoke_env/bin/python" -I -c 'import src; print(src.__file__)')
(cd /tmp && "$smoke_env/bin/python" -I -m experiments.v2_hash_chain.inference_cli smoke)
```

Smoke-тест использует синтетический checkpoint и одноразовые ключи. Ожидается JSON со `state: "ready"`, `backend: "torch-cpu-reference"` и `output: [[2.0]]`. Базовый wheel без профиля `[v2]` не требует NumPy или Cryptography и поддерживает базовые импорты; запуск v2 требует обе зависимости.

## Запуск локального артефакта

```bash
python -m experiments.v2_hash_chain.inference_cli run \
  --artifact checkpoint.pt --manifest manifest.json --signature manifest.sig \
  --public-key deploy-pubkey.bin --secret-file runtime-secret.bin \
  --config layers.json --input rows.json --seed 0 --warmups 3 --repeats 10
```

- Ключ для проверки подписи и конфигурацию слоёв выдаёт доверенная среда, независимо от артефакта. Подпись Ed25519 отделена от манифеста: 64 байта подписи и 32 байта открытого ключа в raw-формате. Закрытый ключ подписи не нужен на машине инференса. Отдельный файл секрета v2 должен принадлежать пользователю процесса и не быть доступным группе или остальным; для `run` требуется POSIX.
- `layers.json` содержит `version: 1` и упорядоченный массив `layers`. Каждый описатель содержит `id`, `in_features`, `out_features`, `rank`, `alpha`, `pool_size` и `bias`. Соседние слои должны иметь совместимые размерности. `rows.json` — массив строк чисел ширины входа первого слоя. `--seed` — явная позиция в диапазоне uint64.
- Checkpoint — сохранённый `torch.save` словарь тензоров CPU FP32, с именами `<id>.base_linear.weight`, `<id>.A_prime`, `<id>.B_prime` и опциональным `<id>.base_linear.bias`. `torch.load(weights_only=True)` получает проверенные неизменяемые байты. CLI валидирует схему, размерности, конечность значений и ограничения размера. Предназначен только для артефактов из доверенного контура выпуска.
- `ReleaseManifest.from_artifact(...).to_bytes()` формирует канонический манифест v1 для подписания вне машины инференса. Манифест включает версии схемы и байтового формата, порядок ID слоёв, длину и SHA-256 checkpoint. Публикация через `SnapshotStore` возможна только после `loaded → verified → bound → ready`. Ошибка целостности останавливает загрузку кандидата; уже активный снимок не заменяется. Контекст позиции принадлежит запросу, а опубликованную модель нельзя изменять на месте.
- Тайминг необязателен. При `--repeats` CLI отдельно сообщает время проверки/привязки и замеры CPU-инференса после прогрева; p95 — оценка latency для указанных входных строк, не throughput целевой LLM.

## Воспроизводимая проверка ветки

Область проверки — Linux x86-64, Python 3.12.16, PyTorch 2.7.1+cpu, NumPy 2.3.5, Cryptography 51.0.1, pytest 9.2.0. Для проверки используйте [зафиксированный CPU-профиль](requirements/README.md), а не произвольную комбинацию версий из допустимых диапазонов метаданных wheel.

```bash
OMP_NUM_THREADS=2 python -m pytest -q \
  tests/test_basis_shield.py::test_mathematical_equivalence_valid_key \
  tests/test_basis_shield.py::test_no_plain_lora_or_key_in_state_dict_or_memory \
  tests/test_plain_lora_validation.py tests/test_plain_lora_release.py \
  tests/test_release_artifact.py tests/test_v2_hash_validation.py \
  tests/test_v2_tensor_contract.py tests/test_v2_snapshot.py \
  tests/test_v2_utility_metrics.py tests/test_v2_timing.py \
  tests/test_v2_native_loader.py tests/test_v2_inference_cli.py

make -C cpp BUILD_DIR="$(mktemp -d)" CXXFLAGS='-O3 -DNDEBUG' test demo
UBSAN_OPTIONS=halt_on_error=1 make -C cpp BUILD_DIR="$(mktemp -d)" \
  CXXFLAGS='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer' test demo

cmake_build="$(mktemp -d)"
cmake -S cpp -B "$cmake_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$cmake_build"
ctest --test-dir "$cmake_build" --output-on-failure
```

Отдельные директории обязательны при смене флагов Make. В среде приёмки ASan/UBSan запускались с `ASAN_OPTIONS=detect_leaks=0`: песочница не поддерживает LeakSanitizer, поэтому утечки не проверены. Дополнительная побитовая сверка C++ касалась зафиксированных эталонных значений; она не означает побитового совпадения произвольных шагов с PyTorch и другими компиляторами.

## Границы приёмки

- Utility-оценка использует непересекающийся held-out набор и NLL, суммированный по целевым токенам после каузального сдвига. Исторические результаты README рассчитаны по иной методике и не доказывают качество кандидата. Синтетические проверки формулы не заменяют измерение целевой модели.
- CPU-приёмка не подтверждает CUDA, нативный backend, производительность на целевой LLM или готовность сервиса к production. Для них нужны проверенный артефакт целевой модели, зафиксированная версия модели и токенизатора, зафиксированные версии драйвера и CUDA и повторный замер изолированного штатного инференса на целевой машине.
- Проверка манифеста относится к загружаемому артефакту и отдельно настроенному контуру доверия. Это не гарантия изоляции Python-процесса и не оценка устойчивости защитного механизма.
