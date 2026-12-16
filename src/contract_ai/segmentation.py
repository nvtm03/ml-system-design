"""Lossless document segmentation (baselines and semantic heuristic model) + block relation graph."""

from __future__ import annotations

import re

from contract_ai.methodology import BLOCK_TYPES_BY_DOC_TYPE, CANONICAL_CONFLICT_PAIRS
from contract_ai.schemas import Block, Edge

_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:Раздел|Глава|Статья)\s+\d+[.)]?"
    r"|\d{1,2}(?:\.\d{1,2}){0,2}[.)]\s+[А-ЯЁA-Z«\"(]"
    r"|[IVXLCDM]+\.\s+[А-ЯЁA-Z]"
    r"|[А-ЯЁA-Z][А-ЯЁA-Z\s,–-]{5,}$"
    r")"
)

_BLOCK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "operator_and_subject": ("оператор", "инн", "огрн", "субъект", "преамбула", "паспорт", "заявитель"),
    "data_categories": ("категории персональных данных", "состав персональных данных", "фамилия", "биометри"),
    "purposes": ("цель обработки", "цели обработки", "в целях", "консультац", "маркетинг"),
    "processing_actions": ("действия с персональными данными", "способы обработки", "автоматизац", "сбор, запись"),
    "third_parties_and_cross_border": (
        "третьим лицам",
        "поручению",
        "партнерам",
        "трансгранич",
        "иностранн",
        "сша",
        "ес",
    ),
    "term_and_retention": ("срок действия согласия", "срок хранения", "бессрочн", "уничтожен", "до момента отзыва"),
    "withdrawal_procedure": ("отозвано", "отзыв согласия", "прекращает обработку", "нотариальн", "календарных дней"),
    "signature_and_date": ("подпись", "дата", "галочк", "чекбокс", "акцепт"),
    "general_scope_and_terms": ("общие положения", "термины и определения", "настоящая политика"),
    "legal_bases_and_principles": ("правовые основания", "принципы обработки", "ст. 6", "152-фз"),
    "data_and_purposes": ("перечень данных и цели", "объем и категории", "цели сбора"),
    "retention_and_localization": ("локализ", "территории российской федерации", "баз данных", "сроки хранения"),
    "security_measures": ("меры защиты", "безопасност", "шифрован", "ст. 19"),
    "subject_rights_and_withdrawal": ("права субъекта", "отзыв", "удаление", "уточнение", "обращение"),
    "cookies_and_analytics": ("cookie", "куки", "метрика", "веб-аналитик"),
    "policy_updates_and_contacts": ("изменение политики", "контакты", "dpo", "реквизиты оператора"),
    "subject_and_acceptance": ("предмет", "акцепт", "пользовательское соглашение", "оферт"),
    "registration_and_account": ("регистрац", "аккаунт", "учетная запись", "логин"),
    "rights_and_obligations": ("права и обязанности", "запрещается", "пользователь обязан"),
    "payment_and_pricing": ("оплат", "стоимость", "тариф", "акт", "вознагражден", "аванс", "возврат"),
    "ip_and_content": ("интеллектуальн", "исключительные права", "контент", "лицензия"),
    "changes_and_termination": ("изменение условий", "расторжен", "в одностороннем порядке", "уведомлен", "отказ"),
    "liability_and_warranties": ("ответственност", "неустойк", "приостанавливать", "убытки", "умысел", "ст. 328"),
    "personal_data_clause": ("персональных данных", "обработка данных", "конфиденциальност"),
    "disputes_and_misc": ("разрешение споров", "подсудность", "претензионный", "форс-мажор", "применимое право"),
}

_BLOCK_TITLES_RU: dict[str, str] = {
    "operator_and_subject": "Оператор и субъект ПДн",
    "data_categories": "Состав персональных данных",
    "purposes": "Цели обработки ПДн",
    "processing_actions": "Действия и способы обработки",
    "third_parties_and_cross_border": "Третьи лица и трансграничная передача",
    "term_and_retention": "Срок действия и хранения",
    "withdrawal_procedure": "Порядок отзыва согласия",
    "signature_and_date": "Акцепт, подпись и дата",
    "general_scope_and_terms": "Общие положения и термины",
    "legal_bases_and_principles": "Правовые основания обработки",
    "data_and_purposes": "Данные и цели обработки",
    "retention_and_localization": "Хранение и локализация БД в РФ",
    "security_measures": "Меры защиты данных",
    "subject_rights_and_withdrawal": "Права субъектов и отзыв",
    "cookies_and_analytics": "Cookies и аналитика",
    "policy_updates_and_contacts": "Обновление политики и контакты",
    "subject_and_acceptance": "Предмет соглашения и акцепт",
    "registration_and_account": "Регистрация и аккаунт",
    "rights_and_obligations": "Права и обязанности сторон",
    "payment_and_pricing": "Цена, оплата и расчёты",
    "ip_and_content": "Интеллектуальная собственность",
    "changes_and_termination": "Изменение условий и расторжение",
    "liability_and_warranties": "Ответственность и гарантии",
    "personal_data_clause": "Условия о персональных данных",
    "disputes_and_misc": "Споры и заключительные положения",
}


def split_blocks_fixed(text: str, max_chars: int = 2500) -> list[dict[str, int | str]]:
    """Naive baseline splitter: slices text by paragraphs/newlines up to max_chars."""
    if not text:
        return []
    blocks: list[dict[str, int | str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        end = min(pos + max_chars, n)
        if end < n:
            split_at = text.rfind("\n", pos, end)
            if split_at > pos:
                end = split_at + 1
        blocks.append({"start": pos, "end": end, "text": text[pos:end]})
        pos = end
    return blocks


def split_blocks_headings(text: str) -> list[dict[str, int | str]]:
    """Rule-based heading/numbered-clause baseline with 100% lossless span coverage."""
    if not text:
        return []
    starts = [0]
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if offset > 0 and stripped and _HEADING_RE.match(stripped):
            starts.append(offset)
        offset += len(line)

    if len(starts) == 1:
        # Fallback to paragraph boundaries if there are no numbered headings
        offset = 0
        prev_blank = False
        for line in text.splitlines(keepends=True):
            is_blank = not line.strip()
            if offset > 0 and not is_blank and prev_blank:
                starts.append(offset)
            prev_blank = is_blank
            offset += len(line)

    starts = sorted(set(starts))
    spans: list[dict[str, int | str]] = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
        if end > start:
            spans.append({"start": start, "end": end, "text": text[start:end]})
    return spans


def infer_doc_type(text: str, hint: str = "unknown") -> str:
    """Infer document type when doc_type='unknown'."""
    if hint in BLOCK_TYPES_BY_DOC_TYPE:
        return hint
    low = text.lower()
    if "согласие" in low and ("субъект" in low or "обработку персональных данных" in low) and len(text) < 10_000:
        return "consent"
    if "политика" in low and "персональных данных" in low:
        return "privacy"
    return "terms"


def classify_block_type(chunk_text: str, doc_type: str, position_ratio: float) -> str:
    """Classify a segment into the canonical taxonomy for the given doc_type."""
    candidates = BLOCK_TYPES_BY_DOC_TYPE.get(doc_type, BLOCK_TYPES_BY_DOC_TYPE["terms"])
    low = chunk_text.lower()
    best_type = candidates[0]
    best_score = 0
    for btype in candidates:
        keywords = _BLOCK_KEYWORDS.get(btype, ())
        score = sum(low.count(kw) for kw in keywords)
        if score > best_score:
            best_score = score
            best_type = btype
    if best_score == 0:
        idx = min(int(position_ratio * len(candidates)), len(candidates) - 1)
        best_type = candidates[idx]
    return best_type


def _merge_adjacent_same_type(raw_blocks: list[dict[str, object]], full_text: str) -> list[dict[str, object]]:
    """Merge consecutive blocks with identical block_type while keeping exact char boundaries."""
    if not raw_blocks:
        return []
    merged: list[dict[str, object]] = [dict(raw_blocks[0])]
    for item in raw_blocks[1:]:
        prev = merged[-1]
        if prev["block_type"] == item["block_type"] and int(prev["end"]) == int(item["start"]):
            prev["end"] = item["end"]
            prev["text"] = full_text[int(prev["start"]) : int(prev["end"])]
        else:
            merged.append(dict(item))
    return merged


def _summarize_block(text: str) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= 140:
        return clean
    return clean[:137].rstrip() + "..."


def decompose_document(text: str, doc_type: str = "unknown") -> tuple[str, list[Block], list[str], list[Edge], bool]:
    """Decompose contract text into typed semantic blocks, missing sections, and relation edges."""
    resolved_type = infer_doc_type(text, doc_type)
    raw_spans = split_blocks_headings(text)
    if not raw_spans:
        raw_spans = [{"start": 0, "end": len(text), "text": text}]

    total_len = max(len(text), 1)
    tagged: list[dict[str, object]] = []
    for span in raw_spans:
        start = int(span["start"])
        end = int(span["end"])
        chunk = str(span["text"])
        if not chunk.strip() and tagged:
            tagged[-1]["end"] = end
            tagged[-1]["text"] = text[int(tagged[-1]["start"]) : end]
            continue
        btype = classify_block_type(chunk, resolved_type, start / total_len)
        tagged.append({"start": start, "end": end, "text": chunk, "block_type": btype})

    merged = _merge_adjacent_same_type(tagged, text)
    blocks: list[Block] = []
    for idx, item in enumerate(merged, start=1):
        btype = str(item["block_type"])
        btext = str(item["text"])
        blocks.append(
            Block(
                id=f"b{idx:03d}",
                block_type=btype,
                title=_BLOCK_TITLES_RU.get(btype, btype),
                summary=_summarize_block(btext),
                start=int(item["start"]),
                end=int(item["end"]),
                text=btext,
            )
        )

    present_types = {b.block_type for b in blocks}
    expected_types = BLOCK_TYPES_BY_DOC_TYPE.get(resolved_type, ())
    missing_blocks = [bt for bt in expected_types if bt not in present_types]

    edges: list[Edge] = []
    edge_idx = 1
    by_type: dict[str, list[Block]] = {}
    for b in blocks:
        by_type.setdefault(b.block_type, []).append(b)

    for src_type, dst_type, desc in CANONICAL_CONFLICT_PAIRS:
        if src_type in by_type and dst_type in by_type:
            src_block = by_type[src_type][0]
            dst_block = by_type[dst_type][0]
            edges.append(
                Edge(
                    id=f"e{edge_idx:03d}",
                    source_id=src_block.id,
                    target_id=dst_block.id,
                    relation="dependency",
                    description=desc,
                )
            )
            edge_idx += 1

    covered = "".join(b.text for b in blocks)
    lossless = covered == text
    return resolved_type, blocks, missing_blocks, edges, lossless
