# Track A — Modular JAX Architecture Lab (`50M -> 150M`)

Чистый, воспроизводимый исследовательский стек на **Pure JAX + Optax**, спроектированный для:
1. Мгновенных локальных юнит-тестов и проверок градиентов на CPU (Windows / Linux).
2. Обучения `50M -> 150M` и поштучных абляций на бесплатном **Kaggle `TPU v5e-8`** (8 чипов, 128 GB HBM, нативный `bfloat16`).

## Почему Pure JAX + Optax (без привязки к версии Flax)

- **Ноль конфликтов версий** между локальным ПК и средой Kaggle TPU.
- **Прозрачное разделение параметров для `MuonH` vs `AdamW`:** 2D-матрицы скрытых слоев автоматически идут в `MuonH`, а эмбеддинги, Engram-таблицы, нормы и mHC-маршрутизаторы — в `AdamW`.
- **Нативный SPMD data-parallel sharding** на 8 чипах `TPU v5e-8` через `jax.sharding.Mesh` + `NamedSharding`.

## Реализованные модули (каждый включается флагом в YAML)

| Флаг в конфиге | Модуль | Что проверяем в абляции |
|---|---|---|
| `mhc_streams: 4` | **mHC (Sinkhorn-Knopp)** | 4 параллельных остаточных потока, $H_{\text{res}}$ на многограннике Биркгофа (дважды стохастическая матрица) |
| `use_engram: true` | **Engram Conditional Memory** | $O(1)$ мульти-хэш биграмм/триграмм + RMSNorm контекстный гейт + causal Depthwise Conv1D + по-поточные ключи при `mhc_streams > 1` |
| `num_loops: 2` | **Looped Transformer** | Повторный прогон центрального блока слоев с шаговым кондиционированием (эффективная глубина 2× при 1× параметрах) |
| `use_muonh: true` | **MuonH + WSD** | Ортогонализация Ньютона-Шульца + проекция на гиперсферу фиксированного радиуса $R = \|W_0\|_F$ |
| `mtp_steps: 1` | **ECHO / MTP Head** | Предсказание следующего+1 токена с переиспользованием весов (опционально) |

## Быстрый старт (локально)

```powershell
cd c:\WorkSpace\LLM\track_a_arch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python -m track_a.train --config configs/toy_local.yaml
```

## Запуск абляций на Kaggle `TPU v5e-8`

Открой и загрузи на Kaggle готовый ноутбук [`notebooks/kaggle_tpu_v5e8_runner.ipynb`](notebooks/kaggle_tpu_v5e8_runner.ipynb) (выбрав Accelerator: **TPU VM v5e-8**).

Рекомендуемый порядок честных экспериментов для графиков в заявку на грант:
1. `configs/baseline_50m.yaml` — чистый Transformer + AdamW + WSD.
2. `configs/ablation_50m_muonh.yaml` — только + `MuonH`.
3. `configs/ablation_50m_mhc.yaml` — + `MuonH` + `4-stream mHC`.
4. `configs/full_50m.yaml` — + `MuonH` + `mHC` + `Engram` + `Looped`.
5. `configs/baseline_150m.yaml` vs `configs/full_150m.yaml` — главная кривая масштабирования (`bits-per-byte` vs FLOPs/tokens).
