# LLM Frontier Lab — Dual-Track Workspace (Track A + Track B)

Открытая двухтрековая лаборатория для компактных reasoning-моделей, заточенная под реальный бюджет без платных кластеров (локальная `RTX 3050m` для разработки и юнит-тестов + бесплатные **Colab `TPU v5e-1`** и **Kaggle `GPU T4 x2`** для прогонов).

---

## Track A — Проверенная лестница скейлинга `50M → 150M` (`FineWeb-Edu`, `TPU v5e-1`)

Оба масштаба прогнаны на **чистом JAX/Optax** на реальном **Google Colab `TPU v5e-1`**: 400 шагов (**26.2M реальных токенов** `FineWeb-Edu`, одинаковый батч `65,536` токенов/шаг, фиксированная валидация, **0 спайков лосса**).

### Масштаб `150M` (`18` слоёв, `d_model = 768`)

![150M Equal-FLOPs Scaling Ladder on FineWeb-Edu](track_a_arch/assets/scaling_150m_tpu_v5e1.png)

| Конфиг (`150M`) | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | Дельта к предыдущему | `Tok/s` (1× v5e) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_150m` (`AdamW 3e-3`) | 113.28M | 0 | `5.2447` | `1.8916` | — | `50,499` | `0` |
| `ablation_150m_muonh` (`+ MuonH`) | 113.28M | 0 | **`4.3314`** | **`1.5622`** | **`-0.913 nats` (`-0.329 BPB`)** | `49,188` | `0` |
| `ablation_150m_mhc_engram` (`+ 4-stream mHC + Engram 5× LR`) | 117.04M (+3.3%) | 33.55M | **`4.2272`** | **`1.5246`** | **`-0.104 nats` (`-0.038 BPB`)** | `12,750` | `0` |

### Масштаб `50M` (`8` слоёв, `d_model = 512`)

![50M Equal-FLOPs Ablation on FineWeb-Edu](track_a_arch/assets/ablation_50m_round2.jpg)

| Конфиг (`50M`) | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | Дельта к предыдущему | `Tok/s` (1× v5e) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_50m` (`AdamW 3e-3`) | 23.60M | 0 | `5.5174` | `1.9900` | — | `133,868` | `0` |
| `ablation_50m_muonh` (`+ MuonH`) | 23.60M | 0 | **`4.4650`** | **`1.6104`** | **`-1.052 nats` (`-0.380 BPB`)** | `132,005` | `0` |
| `ablation_50m_mhc` (`+ 4-stream mHC`) | 24.42M (+3.5%) | 0 | **`4.3672`** | **`1.5751`** | **`-0.098 nats` (`-0.035 BPB`)** | `46,981` | `0` |
| `ablation_50m_mhc_engram` (`+ Engram 5× LR`) | 25.08M (+2.7%) | 16.78M | **`4.3506`** | **`1.5691`** | **`-0.017 nats` (`-0.006 BPB`)** | `43,822` | `0` |

### Главные выводы скейлинга `50M → 150M`
- **Межмасштабный выигрыш:** наш `50M` стек (`MuonH + 4-stream mHC + Engram`, всего **25.1M** активных весов, `1.5691 BPB`) уверенно бьёт ванильный `150M` Transformer на `AdamW` (**113.3M** активных весов, `1.8916 BPB`) на **`-0.323 BPB` (`-0.894 nats`)** и почти догоняет `150M + MuonH` (`1.5622 BPB`) при **4.5× меньшем числе активных параметров**.
- **`MuonH` (Muon + Hyperball):** даёт `-0.913 nats` на `150M` (`-1.052 nats` на `50M`) практически **бесплатно по времени** (`49.2k` vs `50.5k tok/s`, оверхед всего `2.6%`).
- **`4-stream mHC + Engram (5× LR)`:** стабильно удерживает лучшую кривую валидации **на каждом контрольном замере по FLOPs и токенам** вплоть до `150M` (`-0.104 nats` поверх `MuonH`, `-1.018 nats` поверх `AdamW`, **0 спайков**).

### Что не сработало и честные инженерные ограничения (Failed Experiments & Tradeoffs)
1. **Wall-clock цена unfused 4-stream `mHC + Engram` на XLA:** при выигрыше ~15–20% по теоретическим FLOPs, без кастомного fused Pallas/Triton-ядра 4-поточный residual-трафик в `18` слоях даёт замедление в **~3.9× по `tok/s`** (`12.8k` vs `49.2k tok/s` на 1× `TPU v5e-1`). Для продакшен-ускорения обязателен fused kernel (как в оригинальной статье DeepSeek mHC).
2. **`Looped Transformer (8 → 12 слоёв)` проиграл по Equal-FLOPs:** на `50M` добавление рекурсивных проходов подняло FLOPs на +50%, и в пересчёте *на единицу вычислений* кривая `full_50m` легла хуже чистого `MuonH` — поэтому в раунде 2 и на `150M` рекурсия была отключена.
3. **`Engram` с общим `1× LR` не успевал сходиться:** редкие хэш-слоты N-грамм получают на порядок меньше градиентных обновлений за эпоху. Выделение отдельной группы оптимизатора с **`5× LR`** для таблиц `Engram` вывело `mHC + Engram` в чистого лидера на всех точках.
4. **Скрытый OOM на 47 GB RAM в Colab TPU:** `datasets(..., streaming=True)` незаметно импортировал `torch_xla` внутрь нашего JAX-процесса и накапливал Arrow-буферы в RAM. Переход на прямой стример локального Parquet-шарда через `pyarrow` (`data.py`) полностью убрал OOM и ускорил `50M` с `60k` до `134k tok/s`.
5. **Точность Sinkhorn-Knopp на железе TPU:** аппаратный `exp`/`log` в `bfloat16`/TPU давал погрешность суммы столбцов `~8e-5` (против `1e-5` на CPU), что выявилось в юнит-тесте прямо на `TPU v5e-1` и позволило корректно откалибровать численные инварианты.

---

## Структура репозитория

- [`track_a_arch/`](track_a_arch/README.md) — **Трек А (Pure JAX / Optax, под Colab `TPU v5e-1` и Kaggle `TPU v5e-8`):**
  Модульная архитектура `50M → 150M` с поштучными абляциями: `Baseline` vs `MuonH` vs `4-stream mHC` vs `Engram` vs `Looped Transformer` vs `ECHO-MTP`.
  - `50M` абляция в Colab: [`colab_runner.ipynb`](track_a_arch/notebooks/colab_runner.ipynb)
  - `150M` Scaling Ladder в Colab: [`colab_150m_scaling.ipynb`](track_a_arch/notebooks/colab_150m_scaling.ipynb)
  - Мультичиповый запуск на Kaggle `TPU v5e-8`: [`kaggle_tpu_v5e8_runner.ipynb`](track_a_arch/notebooks/kaggle_tpu_v5e8_runner.ipynb)

- [`track_b_posttrain/`](track_b_posttrain/README.md) — **Трек Б (PyTorch + DuckDB/Parquet, под Kaggle `2×T4` / GPU):**
  Пост-тренинг, верификация и диагностика компактных моделей конца 2026 года (**`Qwen3.5-0.8B / 2B / 4B`** + **`Qwen3.5-9B`** teacher, а также `Qwen3` и другие HF-модели через универсальный `hf_loader.py`):
  - **Анти-читерский параметрический фаззинг-харнес (`tasks.py`, `verifier.py`):** 18 задач, AST-блокировка побегов/хардкодинга, subprocess-песочница, чистый замер времени и `tracemalloc`, compute-budgeted награда.
  - **DuckDB / Parquet Token-Entropy Profiler (`entropy_profiler.py`, `scripts/eval_baseline.py`):** точная энтропия $H_t$ прямо из логитов генерации, разметка топ-20% токенов-развилок (*Beyond the 80/20 Rule*), детектор зацикливания, 4-панельная графика и HTML-тепловые карты.
  - **Пост-тренинг (`formatting.py`, `data_pipeline.py`, `sft.py`, `rw_opd.py`, `audit.py`):** `Hybrid-Thinking` + параллельный tool-calling, маскированный SFT, последовательный 4-стадийный Low-VRAM `RW-OPD` и 6-фильтровый аудит утечек.
  - Запуск бейзлайна `Qwen3.5` vs `Qwen3` на Kaggle `2×T4`: [`kaggle_2xt4_eval_profiler.ipynb`](track_b_posttrain/notebooks/kaggle_2xt4_eval_profiler.ipynb)
