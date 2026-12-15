# LLM Frontier Lab — Dual-Track Workspace (Track A + Track B)

Этот репозиторий реализует двухтрековый план разработки современной компактной LLM под реальный бюджет (локальная `RTX 3050m` для быстрой разработки/тестов + бесплатные **Colab `TPU v5e-1`** / **Kaggle `TPU v5e-8` & `2×T4`** для обучения).

## Первые экспериментальные результаты (`50M` Equal-FLOPs на `FineWeb-Edu`, `TPU v5e-1`)

Контролируемая абляция на 400 шагах (**26.2M реальных токенов** `FineWeb-Edu`, одинаковый глобальный батч `65,536` токенов/шаг, фиксированная валидация, **0 спайков лосса**):

![50M Equal-FLOPs Ablation on FineWeb-Edu](track_a_arch/assets/ablation_50m_round2.jpg)

| Конфиг | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | Дельта к предыдущему | `Tok/s` (1× v5e) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_50m` (сильный `AdamW 3e-3`) | 23.60M | 0 | `5.5174` | `1.9900` | — | `133,868` | `0` |
| `ablation_50m_muonh` (`+ MuonH`) | 23.60M | 0 | **`4.4650`** | **`1.6104`** | **`-1.052 nats` (`-0.380 BPB`)** | `132,005` | `0` |
| `ablation_50m_mhc` (`+ 4-stream mHC`) | 24.42M (+3.5%) | 0 | **`4.3672`** | **`1.5751`** | **`-0.098 nats` (`-0.035 BPB`)** | `46,981` | `0` |
| `ablation_50m_mhc_engram` (`+ Engram 5× LR`) | 25.08M (+2.7%) | 16.78M | **`4.3506`** | **`1.5691`** | **`-0.017 nats` (`-0.006 BPB`)** | `43,822` | `0` |

**Главные выводы:**
- **`MuonH` (Muon + Hyperball)** обходит сильный `AdamW (3e-3)` на **`-1.052 nats` (`-0.380 BPB`)** при идентичных FLOPs и той же скорости.
- **`4-stream mHC` (Sinkhorn-Knopp на многограннике Биркгофа)** поверх `MuonH` дает еще **`-0.098 nats`** (~20% экономии FLOPs на левом графике) за +3.5% активных весов.
- **`Engram` ($O(1)$ таблица биграмм/триграмм + `5×` LR + по-поточное гейтирование с mHC)** стабильно удерживает самую низкую кривую валидации на всех контрольных точках.

---

## Структура репозитория

- [`track_a_arch/`](track_a_arch/README.md) — **Трек А (Pure JAX / Optax, под Colab `TPU v5e-1` и Kaggle `TPU v5e-8`):**
  Модульная архитектура `50M -> 150M` с поштучными абляциями: `Baseline` vs `MuonH` vs `4-stream mHC` vs `Engram` vs `Looped Transformer` vs `ECHO-MTP`.
  - Быстрый запуск `50M` в Colab: [`colab_runner.ipynb`](track_a_arch/notebooks/colab_runner.ipynb)
  - Scaling Ladder `150M` в Colab: [`colab_150m_scaling.ipynb`](track_a_arch/notebooks/colab_150m_scaling.ipynb)
  - Мультичиповый запуск на Kaggle `TPU v5e-8`: [`kaggle_tpu_v5e8_runner.ipynb`](track_a_arch/notebooks/kaggle_tpu_v5e8_runner.ipynb)

- [`track_b_posttrain/`](track_b_posttrain/README.md) — **Трек Б (PyTorch, под Kaggle `2×T4` / GPU):**
  Полный низкопамятевый пайплайн пост-трейна:
  - `Hybrid-Thinking` (`thinking` / `non_thinking` / `cross_mode`) + нативный параллельный tool-calling (урок `DeepSeek V4.1 Flash 1214`).
  - Оффлайн-нарезка префиксов (`Targeted Turn Enhancement` + `Capability-Aware` фильтр `teacher >= 0.8 & student <= 0.2`).
  - Маскированный `SFT` (LoRA/QLoRA) + **последовательный 4-стадийный Low-VRAM `RW-OPD`** (выгрузка VRAM между учеником и замороженным учителем).
  - Аудит утечек (6 фильтров + внешний JSONL-логгер вне контекста агента).
