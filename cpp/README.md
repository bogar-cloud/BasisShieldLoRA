# PlainLoRALinear на C++20

Первый этап переноса: обычный CPU-forward `PlainLoRALinear` из
[`src/layers/injector.py`](../src/layers/injector.py) на собственных открытых
весах. Входы и выходы — FP32. Это эталонный исполняемый пример, не отдельная
библиотека и не замена Python-модели. Он не загружает чекпойнты и не реализует
защищённые слои, обучение, инъекцию в модель, FP16 или CUDA.

Из корня репозитория, с компилятором C++20 и GNU Make:

```sh
make -C cpp test demo
```

Альтернативно, с CMake 3.20+:

```sh
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release
ctest --test-dir cpp/build -C Release --output-on-failure
```

Демо возвращает `[1, -6]`. Python, PyTorch, скачивание модели и сетевой доступ
для сборки не нужны.

## Контракт

`plain_lora::forward(x, rows, weights)` вычисляет
`x Wᵀ + bias + (alpha / rank) ((x A) B)`. Буферы непрерывные, row-major:

| Буфер | Форма |
|---|---|
| `x` | `[rows, in_features]` |
| `base_weight` | `[out_features, in_features]` |
| `a` | `[in_features, rank]` |
| `b` | `[rank, out_features]` |
| `bias` | `[out_features]` или пустой |
| результат | `[rows, out_features]` |

Ведущие измерения входа, например batch × sequence, можно свернуть в
`rows`. Пустой батч допустим, ширины и ранг должны быть положительными,
`alpha` — конечным. Неверные размеры отклоняются до вычисления. Тесты
проверяют двухстрочный батч на вручную вычисленных значениях, необязательный
bias, нулевой вклад адаптера, пустой батч и неверные формы.

Входные `std::span` не владеют памятью: буферы должны оставаться валидными
до возвращения `forward`. PyTorch может накапливать суммы в другом порядке,
поэтому побитовое совпадение FP32 не гарантируется.
