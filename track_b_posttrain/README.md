# Track B — Low-VRAM Post-Training Pipeline (`SFT -> Sequential RW-OPD -> Audit`)

Боевой пайплайн пост-трейна на **PyTorch** для компактных открытых моделей (`1.5B–3B` на Kaggle `2×T4`, или `7B–8B` через QLoRA), а также для нашей собственной базы из `track_a_arch/`.

## Что реализовано

1. **Двойной режим + параллельный tool-calling ([`formatting.py`](src/track_b/formatting.py)):**
   - Режимы `thinking` (`<think>...</think>`), `non_thinking` (пустой префилл `<think></think>`) и **`cross_mode`** (исторические мысли вырезаны, но текущий ход с `enable_thinking=True`).
   - Нативный `<tool_calls>[...]</tool_calls>` (урок `DeepSeek V4.1 Flash 1214`).
2. **Оффлайн-подготовка префиксов RW-OPD ([`data_pipeline.py`](src/track_b/data_pipeline.py)):**
   - Нарезка многоходовых траекторий прямо перед ходом ассистента (без запуска песочниц во время OPD).
   - `Targeted Turn Enhancement`: авто-разметка `parallel_tool_call`, `tool_error_turn`, `tool_error_recovery`, `intra_turn_loop`, `inter_turn_loop` (**петля сохраняется внутри префикса $x_i$**).
   - `Capability-Aware Sampling`: строго оставляются префиксы, где учитель $\ge 0.8$, а ученик $\le 0.2$, с кэшем ответа учителя $y_i^{\text{teacher}}$.
3. **Маскированный SFT ([`sft.py`](src/track_b/sft.py)):**
   - Кросс-энтропия считается **только по токенам ответа ассистента** (`labels = -100` на промпте), поддержка LoRA / 4-bit QLoRA и gradient checkpointing.
4. **Последовательный 4-стадийный Low-VRAM `RW-OPD` ([`rw_opd.py`](src/track_b/rw_opd.py)):**
   - Жесткая проверка 1-в-1 совпадения токенизатора ученика и учителя (`verify_tokenizer_match`).
   - **Stage 1:** сэмплинг ответов учеником (`temp=1, top_p=1`) + сохранение $\log \pi_{\theta_{\text{old}}}$ → выгрузка ученика на CPU.
   - **Stage 2:** один forward-pass замороженного учителя по $(x_i, y_i)$ (поддерживаются `local_hf` с 4-bit и выгрузкой VRAM, `openai_api`, и `toy` для локальных тестов).
   - **Stage 3 ([`judges.py`](src/track_b/judges.py)):** оценка судьей относительно кэша $y_i^{\text{teacher}}$ → batch min-max $r_i$ → обратный вес $w_i = 1 - r_i$.
   - **Stage 4:** 1 шаг оптимизатора с точным лоссом $\mathcal{L}_{\text{RW-OPD}}$ (клип преимущества `[-10, 10]`, усреднение по длине $T_i$, **без PPO-клиппинга, KL и энтропии**).
5. **Честный аудит и 6 фильтров утечек ([`audit.py`](src/track_b/audit.py)):**
   - Бан доменов Hugging Face / зеркал датасетов, детектор 10 подряд совпадающих токенов из вопроса, внешний JSONL-логгер строго вне контекста агента, кросс-харнесс проверка JSON tool-calls.

## Быстрый старт (локально на RTX 3050m / CPU)

```powershell
cd c:\WorkSpace\LLM\track_b_posttrain
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python scripts/demo_synthetic_data.py --out-dir data
python -m track_b.rw_opd --config configs/rw_opd_toy_local.yaml
```

## Запуск на Kaggle `2×T4`

Используй готовый ноутбук [`notebooks/kaggle_2xt4_track_b.ipynb`](notebooks/kaggle_2xt4_track_b.ipynb) с ускорителем **GPU T4 x2** и **Internet ON**.
