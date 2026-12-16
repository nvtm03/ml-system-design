"""RU legal risk analyzers: Local Keyword Baseline vs Main Decision-Tree Local Model."""

from __future__ import annotations

import re

from contract_ai.methodology import CANONICAL_CONFLICT_PAIRS, CRITERIA_SPECS, EDITION_DATE
from contract_ai.schemas import Block, DecisionChecks, Edge, LegalNormRef, OpenQuestion, RiskFinding

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")

_CONFLICT_TYPE_PAIRS: set[frozenset[str]] = {frozenset((src, dst)) for src, dst, _ in CANONICAL_CONFLICT_PAIRS}

# Baseline patterns: broad triggers without statutory exception checks or abstention logic
_BASELINE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("purpose_open_ended", re.compile(r"(?:любых|иных)\s+(?:цел|коммерческ|маркетинг)|маркетинг|рекламн", re.I)),
    (
        "retention_indefinite",
        re.compile(r"без\s+ограничен\w*\s+срока|бессрочн|до\s+(?:момента\s+)?отзыва|неограничен\w*\s+срок", re.I),
    ),
    ("third_parties_unrestricted", re.compile(r"третьи\w*\s+лиц|партнер\w*|передач\w*\s+(?:данных|пдн)", re.I)),
    (
        "cross_border_unbounded",
        re.compile(r"трансграничн|иностранн\w*\s+государств|зарубежн\w*|сервер\w*\s+.*?(?:ес|сша)", re.I),
    ),
    ("withdrawal_blocked_or_penalized", re.compile(r"отзыв\w*|прекраща\w*\s+обработк|нотариальн", re.I)),
    (
        "changes_no_notice",
        re.compile(r"в\s+одностороннем\s+порядке\s+измен|без\s+(?:предварительного\s+)?уведомлен", re.I),
    ),
    ("changes_no_exit", re.compile(r"без\s+предоставления\s+права\s+на\s+расторжен|аванс\w*\s+не\s+возвращ", re.I)),
    (
        "liability_intentional_excluded",
        re.compile(r"не\s+нес[её]т\s+ответственно|не\s+вправе\s+приостанавливать|не\s+может\s+превышать", re.I),
    ),
]

# External reference indicators -> triggers open_questions in Main model when non-adverse
_EXTERNAL_REF_RE = re.compile(
    r"(?:определенн\w*\s+политикой\s+конфиденциальности|"
    r"указанн\w*\s+в\s+соответствующих\s+документах|"
    r"размещен\w*\s+на\s+(?:ресурсе|сайте)|"
    r"определяются\s+(?:правилами|перечнем|документами)\s*(?:\([^)]+\))?|"
    r"согласно\s+(?:внешнему\s+регламенту|отдельному\s+приложению)|"
    r"приложени\w*\s+№)",
    re.I,
)


_ARTICLE_NUM_RE = re.compile(r"(?:ст\.|стать\w+)\s*(\d+(?:\.\d+)?)", re.I)
_KOAP_PART_RE = re.compile(r"ч\.\s*(\d+(?:[–-]\d+)?)\s*ст\.\s*(13\.11|14\.8)", re.I)
_PRIMARY_LAW_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("152-ФЗ", re.compile(r"152-?фз", re.I)),
    ("38-ФЗ", re.compile(r"38-?фз", re.I)),
    ("ГК РФ", re.compile(r"гк\s+рф", re.I)),
    ("ЗоЗПП", re.compile(r"зозпп|защит\w+\s+прав\s+потребител", re.I)),
)
_STRUCT_REF_RE = re.compile(
    r"(?:(?:ч\.|п\.)\s*(?P<pre_p>\d+(?:\.\d+)?(?:\s*(?:[–-]|,)\s*\d+(?:\.\d+)?)*)\s*)?"
    r"(?:ст\.|стать\w+)\s*(?P<art>\d+(?:\.\d+)?)"
    r"(?:\s*\(?\s*(?:ч\.|п\.)\s*(?P<post_p>\d+(?:\.\d+)?(?:\s*(?:[–-]|,)\s*\d+(?:\.\d+)?)*)\s*\)?)?",
    re.I,
)
_PROHIBITION_ACTION_RE = re.compile(
    r"(?:"
    r"(?:не\s+вправе|не\s+имеет\s+права|не\s+может)\s+(?:хранить|передавать|раскрывать|обрабатывать|собирать|изменять|пересматривать)"
    r"|(?:запрещен[оаы]?|запрещается)\b"
    r"|бессрочн\w*\s+хранен\w*[^.;]*?\s+не\s+допускается"
    r"|передач\w*\s+[^.;]*?(?:третьим|за\s+рубеж|иностранн)[^.;]*?\s+не\s+(?:допускается|осуществляется|производится)"
    r"|изменени\w*\s+[^.;]*?без\s+уведомления[^.;]*?\s+не\s+допускается"
    r")",
    re.I,
)


def _is_prohibited_action(low_sentence: str) -> bool:
    """Return True when a sentence prohibits or denies a potentially risky action."""
    return bool(_PROHIBITION_ACTION_RE.search(low_sentence))


def _expand_part_spec(spec: str | None) -> set[str]:
    if not spec:
        return set()
    parts: set[str] = set()
    for token in spec.split(","):
        cleaned = token.strip()
        range_match = re.match(r"^(\d+)\s*[–-]\s*(\d+)$", cleaned)
        if range_match:
            lo, hi = int(range_match.group(1)), int(range_match.group(2))
            if hi >= lo and (hi - lo) <= 20:
                parts.update(str(v) for v in range(lo, hi + 1))
                continue
        parts.add(cleaned)
    return parts


def _parse_structured_refs(
    law_hint: str,
    article_text: str,
    part_text: str,
) -> dict[tuple[str, str], set[str] | None]:
    """Extract structured (law_code, article) -> optional set of parts/paragraphs."""
    hint_laws = [name for name, pat in _PRIMARY_LAW_PATTERNS if pat.search(law_hint)]
    result: dict[tuple[str, str], set[str] | None] = {}

    for source in (article_text, part_text):
        for seg in source.split(";"):
            law_spans: list[tuple[int, str]] = []
            for name, pat in _PRIMARY_LAW_PATTERNS:
                for lm in pat.finditer(seg):
                    law_spans.append((lm.start(), name))
            law_spans.sort(key=lambda pair: pair[0])

            for rm in _STRUCT_REF_RE.finditer(seg):
                art = rm.group("art")
                if art in ("13.11", "14.8"):
                    continue
                pos = rm.start()
                bound_law: str | None = None
                for l_pos, l_name in law_spans:
                    if l_pos >= pos:
                        bound_law = l_name
                        break
                if bound_law is None and law_spans:
                    bound_law = law_spans[-1][1]
                target_laws = [bound_law] if bound_law else hint_laws
                if not target_laws:
                    continue

                p_set = _expand_part_spec(rm.group("pre_p")) | _expand_part_spec(rm.group("post_p"))
                for law_name in target_laws:
                    key = (law_name, art)
                    existing = result.get(key)
                    if p_set:
                        result[key] = (existing | p_set) if existing else set(p_set)
                    elif key not in result:
                        result[key] = None
    return result


def norm_matches_strict(
    finding_law: str,
    finding_article: str,
    finding_part: str,
    expected_law: str,
    expected_article: str,
    expected_part: str,
) -> bool:
    """Validate structured (law_code, article, part/paragraph) and KoAP sanction part separately."""
    pred_refs = _parse_structured_refs(finding_law, finding_article, finding_part)
    exp_refs = _parse_structured_refs(expected_law, expected_article, expected_part)
    if not exp_refs:
        return False

    substantive_match = False
    for key, exp_parts in exp_refs.items():
        if key not in pred_refs:
            continue
        pred_parts = pred_refs[key]
        if exp_parts is not None:
            if pred_parts is None or not (pred_parts & exp_parts):
                continue
        substantive_match = True
        break

    if not substantive_match:
        return False

    exp_koap = _KOAP_PART_RE.search(expected_part)
    if exp_koap:
        pred_koap = _KOAP_PART_RE.search(finding_part)
        if not pred_koap:
            return False
        exp_p, exp_koap_art = exp_koap.group(1), exp_koap.group(2)
        pred_p, pred_koap_art = pred_koap.group(1), pred_koap.group(2)
        if exp_koap_art != pred_koap_art:
            return False
        if exp_p != pred_p and exp_p not in pred_p.split("–") and exp_p not in pred_p.split("-"):
            return False
    return True


def span_iou(start_a: int, end_a: int, start_b: int, end_b: int) -> float:
    """Compute character-level Intersection-over-Union between two spans."""
    inter = max(0, min(end_a, end_b) - max(start_a, start_b))
    if inter == 0:
        return 0.0
    union = max(end_a, end_b) - min(start_a, start_b)
    return inter / union if union > 0 else 0.0


def _find_best_sentence(block_text: str, pattern: re.Pattern[str]) -> tuple[str, int, int]:
    """Locate a self-contained sentence/clause containing the pattern match."""
    sentences = []
    pos = 0
    for chunk in _SENTENCE_SPLIT_RE.split(block_text):
        idx = block_text.find(chunk, pos)
        if idx >= 0 and chunk.strip():
            sentences.append((chunk.strip(), idx, idx + len(chunk.strip())))
            pos = idx + len(chunk)

    for sent, s_start, s_end in sentences:
        if pattern.search(sent):
            return sent, s_start, s_end

    m = pattern.search(block_text)
    if m:
        return m.group(0), m.start(), m.end()
    stripped = block_text.strip()
    start = block_text.find(stripped) if stripped else 0
    return stripped or block_text, max(start, 0), max(start, 0) + len(stripped)


def _norm_ref(criterion_id: str) -> LegalNormRef:
    spec = CRITERIA_SPECS[criterion_id]
    return LegalNormRef(
        law_code=spec["law_code"],
        article=spec["article"],
        part=spec["part"],
        edition_date=EDITION_DATE,
        fine_range=spec["fine_range"],
    )


def analyze_risks_baseline(blocks: list[Block]) -> tuple[list[RiskFinding], list[OpenQuestion]]:
    """Baseline keyword analyzer: broad triggers, no statutory exception filtering, no open_questions."""
    findings: list[RiskFinding] = []
    idx = 1
    for block in blocks:
        for criterion_id, pattern in _BASELINE_PATTERNS:
            if pattern.search(block.text):
                quote, q_start, q_end = _find_best_sentence(block.text, pattern)
                spec = CRITERIA_SPECS[criterion_id]
                findings.append(
                    RiskFinding(
                        id=f"r{idx:03d}",
                        block_id=block.id,
                        criterion_id=criterion_id,
                        category=spec["category"],
                        severity=spec["severity"],  # type: ignore[arg-type]
                        quote=quote,
                        quote_start=block.start + q_start,
                        quote_end=block.start + q_end,
                        reason=spec["reason"],
                        safe_alternative=spec["safe_alternative"],
                        legal_norm=_norm_ref(criterion_id),
                        decision_checks=DecisionChecks(
                            applies_to_block=True,
                            explicit_adverse_trigger=True,
                            not_mitigated_by_supplied_exception=True,
                            context_sufficient=True,
                            quote_includes_action_and_trigger=True,
                        ),
                        related_block_ids=[],
                    )
                )
                idx += 1
    return findings, []


def _check_purpose(sentence: str) -> tuple[bool, bool, str]:
    """Check open-ended purposes/data scope or bundled mandatory ads without opt-out."""
    low = sentence.lower()
    if _is_prohibited_action(low):
        return False, False, ""
    open_ended = bool(
        re.search(
            r"(?:любых|иных)\s+(?:коммерческ\w*|маркетинг\w*|реклам\w*|цел\w*|задач\w*)"
            r"|без\s+связи\s+с\s+(?:функциями|исполнением)"
            r"|сочтет\s+релевантными|по\s+усмотрению\s+оператора"
            r"|(?:любых|иных)\s+(?:данных|сведений).*?в\s+любых\s+объемах"
            r"|без\s+отдельного\s+согласия",
            low,
        )
    )
    bounded = bool(re.search(r"исключительно\s+для\s+цел|конкретн\w*\s+перечн|обезличенн\w*\s+статист", low))
    if open_ended and not bounded:
        return True, False, ""
    if re.search(r"реклам\w*|маркетинг\w*", low) and re.search(
        r"регистр\w*|нажатием|безальтернатив|единое\s+соглас", low
    ):
        if "отдельн" not in low and "отказ" not in low:
            return True, False, ""
    if _EXTERNAL_REF_RE.search(low) and ("цел" in low or "данн" in low or "дополнительн" in low or "услови" in low):
        return False, True, "В тексте дана отсылка к внешним правилам/перечню без раскрытия состава данных и целей."
    return False, False, ""


def _check_retention(sentence: str) -> tuple[bool, bool, str]:
    """Check perpetual or unanchored storage durations (distinguishing consent-until-withdrawal)."""
    low = sentence.lower()
    if _is_prohibited_action(low):
        return False, False, ""
    consent_until_withdrawal = bool(
        re.search(r"согласие\s+действует\s+.*?(?:до\s+(?:момента\s+)?отзыва|до\s+достижения)", low)
    )
    purpose_bounded = bool(re.search(r"до\s+достижения\s+цел|утраты\s+необходимости|\d+\s+(?:год|лет|дн|месяц)", low))
    perpetual = bool(
        re.search(
            r"без\s+ограничен\w*\s+срока|бессрочн\w*|на\s+неопределенн\w*\s+срок|постоянн\w*\s+хранен"
            r"|вне\s+зависимости\s+от\s+достижения\s+цел|после\s+прекращения\s+(?:действия|договора)"
            r"|без\s+установления\s+предельных\s+сроков|закрыт\w*\s+(?:внутренн\w*\s+)?регламент",
            low,
        )
    )
    if perpetual and not (consent_until_withdrawal and purpose_bounded):
        return True, False, ""
    if _EXTERNAL_REF_RE.search(low) and ("срок" in low or "хранен" in low):
        return False, True, "Срок хранения ПДн вынесен во внешний архивный регламент."
    return False, False, ""


def _check_third_parties(sentence: str) -> tuple[bool, bool, str]:
    """Check disclosure to undisclosed/arbitrary recipients without Art. 6(3) 152-FZ safeguards."""
    low = sentence.lower()
    if _is_prohibited_action(low):
        return False, False, ""
    unbounded = bool(
        re.search(
            r"(?:любым|произвольн\w*)\s+(?:третьим\s+лицам|контрагентам|партнерам)"
            r"|по\s+своему\s+усмотрению\s+.*?треть"
            r"|неопределенн\w*\s+круг\w*\s+треть"
            r"|(?:закрыт\w*|непубличн\w*)\s+(?:внутренн\w*\s+)?(?:реестр|перечн|договоренност)"
            r"|без\s+(?:предварительного\s+)?раскрытия\s+(?:их\s+|состава\s+)?(?:наименований|получателей)"
            r"|без\s+фиксации\s+.*?(?:перечня\s+)?целей",
            low,
        )
    )
    mitigated = bool(
        re.search(
            r"(?:по\s+поручению\s+оператора.*?договор|требуем\s+от\s+них\s+соблюдения\s+мер"
            r"|ч\.\s*3\s*ст\.\s*6|агрегирован|обезличен)",
            low,
        )
    )
    if unbounded and not mitigated:
        return True, False, ""
    if _EXTERNAL_REF_RE.search(low) and ("партнер" in low or "провайдер" in low or "треть" in low):
        return False, True, "Перечень получателей/партнёров вынесен в опубликованные документы на ресурсе."
    return False, False, ""


def _check_cross_border(sentence: str) -> tuple[bool, bool, str]:
    """Check foreign transfer/storage lacking Art. 12 safeguards or Art. 18(5) RF localization."""
    low = sentence.lower()
    if _is_prohibited_action(low):
        return False, False, ""
    country_with_data_ctx = bool(
        re.search(r"\b(?:ес|сша)\b", low)
        and re.search(r"(?:данн\w*|пдн|сервер\w*|хостинг\w*|баз\w*|облачн\w*|передач\w*|хранен\w*)", low)
    )
    foreign_context = bool(
        re.search(r"трансграничн|зарубежн|иностранн\w*\s+(?:государств|сервер)", low) or country_with_data_ctx
    )
    adverse_mod = bool(
        re.search(
            r"(?:напрямую|исключительно)\s+на\s+(?:облачн\w*\s+)?сервер"
            r"|без\s+(?:предварительной\s+|должной\s+)?оценки"
            r"|не\s+проводя\s+.*?оценки"
            r"|без\s+(?:предварительного\s+)?(?:информирования|уведомления)\s+(?:уполномоченного\s+органа|роскомнадзора)"
            r"|без\s+локализации\s+в\s+рф"
            r"|в\s+любые\s+иностранн\w*\s+государства|по\s+(?:оперативному\s+)?выбору\s+.*?провайдера",
            low,
        )
    )
    compliant = bool(
        re.search(
            r"(?:оценивает\s+соблюдение\s+конфиденциальности|на\s+территории\s+российской\s+федерации"
            r"|ч\.\s*5\s*ст\.\s*18|с\s+уведомлением\s+роскомнадзора)",
            low,
        )
    )
    if foreign_context and adverse_mod and not compliant:
        return True, False, ""
    if _EXTERNAL_REF_RE.search(low) and ("персональные данные" in low or "трансгранич" in low):
        return False, True, "Условия локализации и трансграничной передачи вынесены во внешнюю Политику."
    return False, False, ""


def _check_withdrawal(sentence: str) -> tuple[bool, bool, str]:
    """Check consent withdrawal obstacles or >30-day delays strictly within PDn withdrawal context."""
    low = sentence.lower()
    withdrawal_context = bool(
        re.search(
            r"отзыв\w*|прекраща\w*\s+обработк|прекращени\w*\s+обработк|уничтожен\w*\s+(?:персональн|данн|пдн)"
            r"|удалени\w*\s+(?:персональн|информац|пдн|аккаунт)",
            low,
        )
    )
    if not withdrawal_context:
        return False, False, ""

    over_30_digits = re.search(r"(?:в\s+течение|в\s+срок\s+до|не\s+позднее)\s+(\d+)\s+(?:календарн|рабоч)\w*\s+дн", low)
    over_30 = bool(over_30_digits and int(over_30_digits.group(1)) > 30)
    has_electronic_channel = bool(
        re.search(r"по\s*ссылке|в\s+личном\s+кабинете|на\s+e-?mail|на\s+адрес\s+электронной", low)
    )
    barrier = bool(
        re.search(
            r"исключительно\s+в\s+нотариальн|нотариальн\w*\s+заверен"
            r"|отзыв\s+(?:согласия\s+)?не\s+допускается|штраф\s+за\s+отзыв"
            r"|рассыл\w*\s+сохраня\w*\s+до\s+окончания",
            low,
        )
    )
    if (over_30 or barrier) and not has_electronic_channel:
        return True, False, ""
    return False, False, ""


def _check_unilateral_changes(sentence: str) -> str | None:
    low = sentence.lower()
    if (
        not _is_prohibited_action(low)
        and re.search(r"без\s+(?:предварительного\s+)?уведомления", low)
        and re.search(r"измен|редакц|тариф", low)
    ):
        return "changes_no_notice"
    if re.search(r"без\s+предоставления\s+права\s+на\s+расторжен|не\s+вправе\s+отказаться.*?изменен", low):
        return "changes_no_exit"
    return None


def _check_liability(sentence: str) -> str | None:
    low = sentence.lower()
    if re.search(r"не\s+вправе\s+приостанавливать\s+(?:оказание\s+услуг|исполнение)", low):
        return "liability_intentional_excluded"
    has_exclusion_mod = bool(
        re.search(
            r"освобожда\w*\s+от\s+ответственно|не\s+нес[её]т\s+ответственно|ответственно\w*\s+исключа"
            r"|исключа\w*\s+(?:любую\s+)?ответственно|ограничива\w*\s+ответственно|не\s+может\s+превышать"
            r"|не\s+подлеж\w*\s+возмещен",
            low,
        )
    )
    if has_exclusion_mod and re.search(r"(?:осознанное|умышленное)\s+(?:неисполнение|нарушение)|умысл\w*|умысел", low):
        return "liability_intentional_excluded"
    if re.search(r"взыскание\s+реального\s+ущерба.*?исключается", low):
        return "liability_intentional_excluded"
    if re.search(
        r"(?:физических\s+лиц,\s*использующих\s+платные|потребител\w*)"
        r".*?(?:перерасчету\s+не\s+подлежат|не\s+подлеж\w*\s+возврату|по\s+месту\s+(?:инкорпорации|нахождения\s+исполнителя))",
        low,
    ):
        return "consumer_unfair_terms"
    return None


def analyze_risks_methodology(blocks: list[Block]) -> tuple[list[RiskFinding], list[OpenQuestion], list[Edge]]:
    """Main local analyzer implementing risk-methodology-v6 decision checks, exceptions, and open_questions."""
    findings: list[RiskFinding] = []
    open_questions: list[OpenQuestion] = []
    seen_oq: set[tuple[str, str]] = set()
    r_idx = 1

    for block in blocks:
        pos = 0
        raw_parts = _SENTENCE_SPLIT_RE.split(block.text)
        for part in raw_parts:
            sentence = part.strip()
            if len(sentence) < 12:
                pos += len(part)
                continue
            rel_start = block.text.find(sentence, pos)
            if rel_start < 0:
                rel_start = block.text.find(sentence)
            if rel_start < 0:
                continue
            rel_end = rel_start + len(sentence)
            pos = rel_end

            checks = [
                ("purpose_open_ended", *_check_purpose(sentence)),
                ("retention_indefinite", *_check_retention(sentence)),
                ("third_parties_unrestricted", *_check_third_parties(sentence)),
                ("cross_border_unbounded", *_check_cross_border(sentence)),
                ("withdrawal_blocked_or_penalized", *_check_withdrawal(sentence)),
            ]
            for crit_id, is_risk, needs_ctx, oq_msg in checks:
                spec = CRITERIA_SPECS[crit_id]
                if needs_ctx and (block.id, crit_id) not in seen_oq:
                    seen_oq.add((block.id, crit_id))
                    open_questions.append(
                        OpenQuestion(
                            block_id=block.id,
                            criterion_id=crit_id,
                            category=spec["category"],
                            quote=sentence,
                            missing_fact=oq_msg,
                            question_for_lawyer=(
                                f"Предоставить текст внешнего документа/регламента для проверки ({spec['article']})."
                            ),
                        )
                    )
                elif is_risk:
                    findings.append(
                        RiskFinding(
                            id=f"r{r_idx:03d}",
                            block_id=block.id,
                            criterion_id=crit_id,
                            category=spec["category"],
                            severity=spec["severity"],  # type: ignore[arg-type]
                            quote=sentence,
                            quote_start=block.start + rel_start,
                            quote_end=block.start + rel_end,
                            reason=spec["reason"],
                            safe_alternative=spec["safe_alternative"],
                            legal_norm=_norm_ref(crit_id),
                            decision_checks=DecisionChecks(
                                applies_to_block=True,
                                explicit_adverse_trigger=True,
                                not_mitigated_by_supplied_exception=True,
                                context_sufficient=True,
                                quote_includes_action_and_trigger=True,
                            ),
                            related_block_ids=[],
                        )
                    )
                    r_idx += 1

            uni_crit = _check_unilateral_changes(sentence)
            if uni_crit:
                spec = CRITERIA_SPECS[uni_crit]
                findings.append(
                    RiskFinding(
                        id=f"r{r_idx:03d}",
                        block_id=block.id,
                        criterion_id=uni_crit,
                        category=spec["category"],
                        severity=spec["severity"],  # type: ignore[arg-type]
                        quote=sentence,
                        quote_start=block.start + rel_start,
                        quote_end=block.start + rel_end,
                        reason=spec["reason"],
                        safe_alternative=spec["safe_alternative"],
                        legal_norm=_norm_ref(uni_crit),
                        decision_checks=DecisionChecks(
                            applies_to_block=True,
                            explicit_adverse_trigger=True,
                            not_mitigated_by_supplied_exception=True,
                            context_sufficient=True,
                            quote_includes_action_and_trigger=True,
                        ),
                        related_block_ids=[],
                    )
                )
                r_idx += 1

            liab_crit = _check_liability(sentence)
            if liab_crit:
                spec = CRITERIA_SPECS[liab_crit]
                findings.append(
                    RiskFinding(
                        id=f"r{r_idx:03d}",
                        block_id=block.id,
                        criterion_id=liab_crit,
                        category=spec["category"],
                        severity=spec["severity"],  # type: ignore[arg-type]
                        quote=sentence,
                        quote_start=block.start + rel_start,
                        quote_end=block.start + rel_end,
                        reason=spec["reason"],
                        safe_alternative=spec["safe_alternative"],
                        legal_norm=_norm_ref(liab_crit),
                        decision_checks=DecisionChecks(
                            applies_to_block=True,
                            explicit_adverse_trigger=True,
                            not_mitigated_by_supplied_exception=True,
                            context_sufficient=True,
                            quote_includes_action_and_trigger=True,
                        ),
                        related_block_ids=[],
                    )
                )
                r_idx += 1

    # Mark potential_conflict ONLY for risky block pairs in CANONICAL_CONFLICT_PAIRS (requires legal review)
    risky_blocks = {f.block_id for f in findings}
    conflict_edges: list[Edge] = []
    by_id = {b.id: b for b in blocks}
    for idx, b1 in enumerate(blocks):
        for b2 in blocks[idx + 1 :]:
            if (
                b1.id in risky_blocks
                and b2.id in risky_blocks
                and frozenset((b1.block_type, b2.block_type)) in _CONFLICT_TYPE_PAIRS
            ):
                conflict_edges.append(
                    Edge(
                        id=f"c{len(conflict_edges) + 1:03d}",
                        source_id=b1.id,
                        target_id=b2.id,
                        relation="potential_conflict",
                        description=(
                            f"Потенциальный конфликт рискованных условий в связанных блоках "
                            f"«{by_id[b1.id].title}» и «{by_id[b2.id].title}» (требуется проверка юристом)."
                        ),
                    )
                )
    return findings, open_questions, conflict_edges
