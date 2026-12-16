# Данные проекта (`data/`)

Проект использует **два взаимодополняющих контура данных**:
1. **Англоязычный структурный корпус `CUAD v1`** — для воспроизводимого обучения и сравнения классических ML-моделей многоклассовой/многометочной классификации клауз (`41` категория, `510` контрактов).
2. **Русскоязычный юридический контур (`data/ru_legal/`)** — для оценки сегментации, выявления рисков по праву РФ (152-ФЗ, 38-ФЗ, КоАП РФ ст. 13.11, ГК РФ, ЗоЗПП) и устойчивости к пограничным случаям (чистые контроли vs контролируемые мутации vs нехватка внешнего контекста).

---

## 1. `data/raw/CUADv1.json` (не коммитится в Git)

- **Источник:** [The Atticus Project — CUAD](https://github.com/The-Atticus-Project/cuad), официальный архив на Zenodo: [`CUAD_v1.zip`](https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1) ([страница релиза на Zenodo](https://zenodo.org/records/4595826)), альтернативное зеркало на [Hugging Face (`theatticusproject/cuad`)](https://huggingface.co/datasets/theatticusproject/cuad).
- **Размер:** `40 128 638` байт (~40 МБ, превышает лимит Git/pre-commit `500 KB`, поэтому исключён через `.gitignore`).
- **SHA-256 (`CUADv1.json`):** `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`
- **Воспроизведение на чистом клоне:**
  1. Создайте каталог `data/raw`, скачайте архив `CUAD_v1.zip` (с проверкой HTTP-ошибок `-fL`) и извлеките JSON-файл в `data/raw/CUADv1.json` (если Zenodo недоступен или возвращает `HTTP 403`, скачайте архив `CUAD_v1.zip` вручную с GitHub/Hugging Face и проверьте имя JSON внутри через `unzip -l`):
     ```bash
     mkdir -p data/raw
     curl -fL "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1" -o /tmp/CUAD_v1.zip
     unzip -l /tmp/CUAD_v1.zip
     unzip -oj /tmp/CUAD_v1.zip '*CUAD*.json' -d data/raw
     ```
  2. Проверьте, что итоговый файл назван `data/raw/CUADv1.json`, убедитесь в совпадении контрольной суммы и повторите EDA:
     ```bash
     shasum -a 256 data/raw/CUADv1.json
     uv run python scripts/eda.py data/raw/CUADv1.json --ru-dir data/ru_legal
     ```

---

## 2. `data/ru_legal/` (метаданные, evaluation-наборы и стресс-корпус)

| Файл | Назначение | Объём | Источник |
| :--- | :--- | :---: | :--- |
| `clean_manifest.json` | Манифест очищенного корпуса из **42 реальных документов РФ** (`16` privacy, `13` terms, `13` consent от `22` компаний): длины, число строк, SHA-256, метод экстракции и очищенный DOM-шум. Полные тексты (`Source rights retained by publisher`) не перераспределяются. | 17 КБ | Корпус `LegalTech` |
| `unseen_honest_v2.json` | **18** парных evaluation-кейсов (реальные чистые срезы vs контролируемые мутации + кейсы `abstention_control` для проверки `open_questions`), с указанием `family_id` и символьных границ `target_start`/`target_end`. | 29 КБ | Evaluation `LegalTech` |
| `blind_holdout_v1.json` | **12** слепых holdout-кейсов (6 пар по 5 компаниям: СберТех, Selectel, VK, 2ГИС, Касперский). | 26 КБ | Holdout `LegalTech` |
| `gold_segmentation_v1.json` | **6** эталонных размеченных документов (`3.9–28.2` тыс. симв.) с золотыми границами блоков и типами `block_type`. | 22 КБ | Segmentation `LegalTech` |
| `independent_eval_v1.json` | **20** синтетических регрессионных кейсов (`10` пар по 7 категориям + нейтральные контроли + `2` `abstention_control`), созданных автором проекта для контроля регрессий и ложных срабатываний. | 9 КБ | Синтетический регрессионный набор автора |
| `local_segmentation_eval_v1.json` | **5** синтетических документов РФ (`1.9–2.8` тыс. симв.) с вложенной нумерацией, римскими заголовками и ненумерованными абзацами для регрессионной проверки локальной сегментации. | 21 КБ | Локальный регрессионный эталон |
| `stress_cases_v1.json` | **5** канонических стресс-кейсов (`pdn_01`, `tou_02`, `priv_03`, `pdn_04`, `srv_05`) по ФЗ-152, ст. 13.11 КоАП РФ и ГК РФ с эталонными `safe_alternative`. | 5 КБ | Стресс-корпус проекта |
