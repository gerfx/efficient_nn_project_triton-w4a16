# Llama: квантизация и интеграция

`w4a16.quantize.quantize(w)` принимает конечную CUDA FP16-матрицу `[N,K]` и возвращает `Int4Weights`: `packed` — INT8 `[N, 64*ceil(K/128)]`, `scales` — FP16 `[N,ceil(K/128)]`, `in_features` — исходный K, `group_size=128`. Группы не пересекают строки и дополнены нулями до 128. `q=clamp(round(w/scale),-7,7)` с округлением к ближайшему чётному; scale — округлённый до FP16 `max(abs(group))/7`, ограниченный снизу минимальным нормальным FP16, для нулевой группы равен 1. Два знаковых четырёхбитных кода в дополнительном коде хранятся в байте: первый в младшей половине. Эталон — `w4a16.quantize_ref`, восстановление FP32 — `w4a16.dequantize_ref`.

Сами упакованные веса при K, кратном 128, в 4 раза меньше FP16; с масштабами — в 256/66 ≈ 3,88 раза. Padding повышает затраты, а полная модель дополнительно содержит embedding и другие веса. Временная FP16-копия создаётся при преобразовании каждого слоя; полная деквантованная матрица постоянно не хранится.

`quantize_llama(model)` преобразует модель на месте, возвращая список имён. Заменяются `model.layers.*.self_attn.{q_proj,k_proj,v_proj,o_proj}`, `model.layers.*.mlp.{gate_proj,up_proj,down_proj}` и по умолчанию `lm_head`. Это предварительное решение по техническому предложению: при общих весах embedding остаётся BF16, а для `lm_head` создаётся отдельная INT4-копия, поэтому память этой пары может увеличиться. `quantize_lm_head=False` сохраняет исходный head. Веса BF16 явно переводятся в FP16 с проверкой конечности. Модель и активации должны быть BF16. Для отладки CPU предусмотрен `backend="reference"`; он каждый раз восстанавливает веса и не подходит для замеров скорости. Повторный вызов для уже преобразованной модели отклоняется. Сериализация квантованного checkpoint и повторное связывание весов не реализованы.

Для Triton-backend используются оба собственных ядра: квантизатор и `w4a16.matmul` участника 2. Выходной слой приводит произвольные начальные размерности входа к матрице, затем восстанавливает форму. Исходная реализация matmul требует NVIDIA CUDA с compute capability >= 8.0 и BF16. Поддержка T4 не заявляется и не проверена.

Из корня репозитория в WSL, с установленными драйвером NVIDIA и uv:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python torch==2.8.0 triton==3.4.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python 'transformers==4.57.6' safetensors sentencepiece
uv run --no-project --python .venv/bin/python python -m unittest discover -s llama_int4_reference/tests -v
uv run --no-project --python .venv/bin/python python -m llama_int4_reference.example --tiny
uv run --no-project --python .venv/bin/python python -m llama_int4_reference.example
```

Последняя команда загружает `unsloth/Llama-3.2-1B-Instruct`; нужны сеть и доступ к модели. `--tiny` создаёт случайную маленькую Llama без загрузки; `--reference` выбирает медленный PyTorch backend. Пример вызывает `model(input_ids=..., use_cache=False, return_dict=True).logits`. Проверка GPU и программной среды и ограничения приведены в отчёте к коммиту; скорость и perplexity этим примером не измеряются.

Проверено в WSL2 Ubuntu: NVIDIA GeForce RTX 4060 Ti 8 ГиБ, compute capability 8.9, драйвер 610.62, Python 3.12, PyTorch 2.11.0+cu128, CUDA сборки 12.8, Triton 3.6.0, Transformers 4.57.6. Проверены побитовое совпадение с эталоном, совместимость с matmul и прямой проход случайной маленькой Llama на GPU. Версии 2.8.0/3.4.0 выше следуют окружению исходного репозитория и для новой интеграции здесь отдельно не проверены. Модель 1B в этой среде не проверена: её загрузка не завершилась. T4 не проверен; текущий matmul явно отклоняет compute capability ниже 8.0, поэтому T4 (7.5) им не поддерживается.
