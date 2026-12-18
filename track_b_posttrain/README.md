# Track B — Low-VRAM Post-Training, Anti-Cheat Fuzzing Harness & Entropy Profiler

Боевой пайплайн пост-трейна и верификации на **PyTorch** для самых свежих компактных открытых моделей конца 2026 года (**`Qwen3.5-0.8B / 2B / 4B`** + **`Qwen3.5-9B`** 4-bit teacher с общим токенизатором `248,320`, а также классический GQA `Qwen3-1.7B ← Qwen3-14B` на **Kaggle `2×T4`**) и нашей базы из `track_a_arch/`.

## Что реализовано

1. **Анти-читерский параметрический фаззинг-харнес ([`tasks.py`](src/track_b/tasks.py), [`verifier.py`](src/track_b/verifier.py)):**
   - 18 алгоритмических задач (6 `easy` / 6 `medium` / 6 `hard`) с публичными примерами, скрытыми краевыми случаями, динамическим стресс-фаззингом по сиду и ловушками на асимптотику ($O(N^2)$ / экспоненциальный backtracking).
   - Статический AST-аудит до запуска (блокировка опасных импортов, `eval`/`exec`/`open`, dunder-побегов, заглушек и хардкодинга публичных примеров).
   - Изолированный subprocess-раннер (`python -I`, урезанные builtins, whitelist stdlib, deep-copy входов, таймаут, лимиты `resource` на Linux) с чистым замером времени (отдельно от `tracemalloc`) и пиковой памяти.
   - Многомерная + compute-budgeted награда (корректность + скорость/память только при 100% прохождении + чистота кода − штраф за перерасход токенов на простых задачах).
2. **Траекторный дебаггер и Entropy Profiler на Parquet + DuckDB ([`entropy_profiler.py`](src/track_b/entropy_profiler.py), [`scripts/eval_baseline.py`](scripts/eval_baseline.py)):**
   - Точная по-токенная энтропия Шеннона $H_t = -\sum_v p_t(v)\log p_t(v)$, chosen log-prob, top-2 margin и разметка топ-20% токенов-развилок (*Beyond the 80/20 Rule*) прямо из логитов генерации без лишних forward-пасов (VRAM-safe чанками по 64 токена).
   - Детектор циклов с игнорированием чистых пробелов/отступов Python.
   - Запись `runs.parquet` + `tokens.parquet`, SQL-аналитика в DuckDB (Anti-Cheat Gap, Reward Hack%, Loop%, Pareto `pass / 1k tok`, топ токенов-развилок), 4-панельный график `entropy_diagnostics.png` и автономная HTML-тепловая карта `sample_heatmaps.html`.
3. **Минималистичный RLVR конца 2026 на чистом PyTorch ([`rlvr.py`](src/track_b/rlvr.py), [`scripts/plot_rlvr_ablation.py`](scripts/plot_rlvr_ablation.py)):**
   - **Arm 1 (`configs/rlvr_arm1_vanilla_grpo.yaml`):** базовый `Vanilla GRPO` (симметричный clip `[0.8, 1.2]`, std-нормализация, бинарный 0/1 reward).
   - **Arm 2 (`configs/rlvr_arm2_dapo_drgrpo_8020.yaml`):** `Dr. GRPO` (без std-bias) + `DAPO` (Clip-Higher `[0.80, 1.28]`, global token-level loss, Dynamic Sampling `0/G` и `G/G`) + **80/20 High-Entropy Mask** (градиент только по топ-20% токенов-развилок) + compute-budgeted анти-читерская награда + авто-куррикулум.
   - **Arm 3 (`configs/rlvr_arm3_sapo_tree_grpo.yaml`):** **SAPO** (`Qwen arXiv:2511.20347`, гладкий асимметричный сигмоидный гейт с $\tau_{\text{pos}}, \tau_{\text{neg}}$) + **Equal-Budget Tree-GRPO** (2 ствола × 2 ветки от пика энтропии $t^*$ = ровно 4 листа, пошаговый Monte Carlo credit assignment).
4. **Двойной режим + параллельный tool-calling ([`formatting.py`](src/track_b/formatting.py)):**
   - Режимы `thinking`, `non_thinking` и `cross_mode` + нативный `<tool_calls>[...]</tool_calls>`.
4. **Оффлайн-подготовка префиксов RW-OPD ([`data_pipeline.py`](src/track_b/data_pipeline.py)) & Маскированный SFT ([`sft.py`](src/track_b/sft.py)).**
5. **Последовательный 4-стадийный Low-VRAM `RW-OPD` ([`rw_opd.py`](src/track_b/rw_opd.py), [`judges.py`](src/track_b/judges.py)):**
   - Конфиги под **`Qwen3-1.7B ← Qwen3-14B`** (`configs/sft_qwen3_1.7b_kaggle.yaml`, `configs/rw_opd_qwen3_1.7b_kaggle.yaml`) с жёсткой проверкой 1-в-1 токенизатора (`verify_tokenizer_match`).
6. **Честный аудит и 6 фильтров утечек ([`audit.py`](src/track_b/audit.py)).**

## Быстрый старт (локально на RTX 3050m / CPU)

```powershell
cd c:\WorkSpace\LLM\track_b_posttrain
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python scripts/eval_baseline.py --backend toy --out-dir runs/toy_eval
```

## Запуск на Kaggle `2×T4`

1. **3-way баттл архитектур конца 2026 (`LFM3-1.7B` vs `Gemma 4 E2B-it` vs `Qwen3.5-2B`) + фаззинг-харнес + DuckDB Entropy Profiler:**
   открой [`notebooks/kaggle_2xt4_eval_profiler.ipynb`](notebooks/kaggle_2xt4_eval_profiler.ipynb) (ускоритель **GPU T4 x2**, **Internet ON**, плюс `HF_TOKEN` в Secrets для `Gemma 4`).
2. **3-arm абляция RLVR (`Vanilla GRPO` vs `Dr.GRPO + DAPO + 80/20` vs `SAPO + Equal-Budget Tree-GRPO`):**
   открой [`notebooks/kaggle_2xt4_rlvr_ablation.ipynb`](notebooks/kaggle_2xt4_rlvr_ablation.ipynb).
3. **SFT + Sequential 4-stage `RW-OPD`:**
   [`notebooks/kaggle_2xt4_track_b.ipynb`](notebooks/kaggle_2xt4_track_b.ipynb).
