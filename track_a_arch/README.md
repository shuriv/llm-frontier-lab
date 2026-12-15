# Track A — Modular JAX Architecture Lab (`50M -> 150M`)

Чистый, воспроизводимый исследовательский стек на **Pure JAX + Optax**, спроектированный для:
1. Быстрых локальных юнит-тестов на CPU (Windows / Linux).
2. Контролируемых equal-FLOPs абляций `50M` и `150M` на бесплатных **Colab `TPU v5e-1`** и **Kaggle `TPU v5e-8`** (`bfloat16`, прямой `pyarrow` стриминг `FineWeb-Edu` без `datasets`/`torch_xla`).

## Подтвержденные результаты (`50M` Equal-FLOPs, `FineWeb-Edu`, 26.2M токенов)

![50M Equal-FLOPs Ablation](assets/ablation_50m_round2.jpg)

| Run | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | `Tok/s` (1× v5e) | Spikes |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_50m` (`AdamW 3e-3`) | 23,602,688 | 0 | `5.5174` | `1.9900` | `133,868` | `0` |
| `ablation_50m_muonh` (`+ MuonH`) | 23,602,688 | 0 | `4.4650` | `1.6104` | `132,005` | `0` |
| `ablation_50m_mhc` (`+ 4-stream mHC`) | 24,422,320 | 0 | `4.3672` | `1.5751` | `46,981` | `0` |
| `ablation_50m_mhc_engram` (`+ Engram 5× LR`) | 25,084,336 | 16,777,472 | **`4.3506`** | **`1.5691`** | `43,822` | `0` |

## Реализованные модули (каждый включается флагом в YAML)

| Флаг в конфиге | Модуль | Назначение |
|---|---|---|
| `mhc_streams: 4` | **mHC (fused `bf16` + unrolled 10-iter Sinkhorn-Knopp)** | 4 параллельных остаточных потока, $H_{\text{res}}$ на многограннике Биркгофа |
| `use_engram: true` | **Engram Conditional Memory (`engram_lr_mult: 5.0`)** | $O(1)$ мульти-хэш биграмм/триграмм + `RMSNorm` контекстный гейт (по-поточные ключи с mHC) + causal Depthwise `Conv1D` |
| `num_loops: 2` | **Looped Transformer** | Повторный прогон центрального блока слоев с шаговым кондиционированием |
| `use_muonh: true` | **MuonH + WSD** | 5-шаговая ортогонализация Ньютона-Шульца + Hyperball-проекция на радиус $\|W_0\|_F$ |
| `mtp_steps: 1` | **ECHO / MTP Head** | Предсказание следующего+1 токена с переиспользованием весов (опционально) |

## Быстрый старт (локально)

```powershell
cd c:\WorkSpace\LLM\track_a_arch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python -m track_a.train --config configs/toy_local.yaml
```

## Ноутбуки для облачных TPU

- **50M абляции (Colab `TPU v5e-1`):** [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb)
- **150M Scaling Ladder (Colab `TPU v5e-1`):** [`notebooks/colab_150m_scaling.ipynb`](notebooks/colab_150m_scaling.ipynb)
- **50M + 150M (Kaggle `TPU v5e-8`):** [`notebooks/kaggle_tpu_v5e8_runner.ipynb`](notebooks/kaggle_tpu_v5e8_runner.ipynb)
