"""Реєстр 56 стовпців PhiUSIIL і класифікація їх придатності для URL-only моделі.

ВАЖЛИВО: класифікація складена за назвами стовпців та опублікованим описом набору,
БЕЗ доступу до самого CSV. Перед використанням результатів запустіть
`python -m phishguard.data.audit_columns` на реальному файлі: він перевіряє наявність
і збіг назв, а також порівнює стовпці «URL_DERIVED» з нашими власними ознаками.

Модель НЕ використовує жодного готового стовпця набору як вхідну ознаку: усі ознаки
перераховуються власним кодом із сирого стовпця URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Category(str, Enum):
    ID = "id"                    # службовий ідентифікатор
    TARGET = "target"            # цільова змінна
    RAW_URL = "raw_url"          # сирий URL — джерело власних ознак
    URL_DERIVED = "url_derived"  # у принципі обчислюється з рядка URL (відтворюємо власним кодом)
    DISPUTED = "disputed"        # походження/алгоритм потребує перевірки; не використовується
    CONTENT = "content"          # потребує завантаження сторінки/мережі; заборонено


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    category: Category
    note: str
    own_feature: str | None = None  # відповідна власна ознака (для перевірки збігу)


_C = ColumnInfo
_D = Category.URL_DERIVED
_X = Category.CONTENT
_S = Category.DISPUTED

COLUMNS: tuple[ColumnInfo, ...] = (
    _C("FILENAME", Category.ID, "Ідентифікатор файлу; не ознака. Може кодувати порядок збору -> не використовувати."),
    _C("URL", Category.RAW_URL, "Сирий URL; єдине джерело для власного вилучення ознак."),
    _C("URLLength", _D, "Довжина URL; визначення (з/без схеми) перевірити.", "url_length"),
    _C("Domain", _D, "Хост із URL.", "host_length"),
    _C("DomainLength", _D, "Довжина хоста.", "host_length"),
    _C("IsDomainIP", _D, "Хост — IP-адреса.", "host_is_ip"),
    _C("TLD", _D, "Суфікс; може відрізнятись від нашого публічного суфікса (PSL).", "tld"),
    _C("URLSimilarityIndex", _S, "Індекс подібності до еталонного URL; алгоритм і еталон не відомі -> можливе використання зовнішнього знання/міток."),
    _C("CharContinuationRate", _S, "Показник «неперервності» символів; точне визначення потребує перевірки."),
    _C("TLDLegitimateProb", _S, "Ймовірність легітимності TLD, ймовірно оцінена на корпусі -> ризик витоку мітки."),
    _C("URLCharProb", _S, "Імовірнісна оцінка символів URL, ймовірно на корпусі -> ризик витоку."),
    _C("TLDLength", _D, "Довжина суфікса.", "tld_length"),
    _C("NoOfSubDomain", _D, "Кількість піддоменів.", "host_num_subdomains"),
    _C("HasObfuscation", _D, "Наявність обфускації; визначення потребує перевірки.", "url_num_encoded"),
    _C("NoOfObfuscatedChar", _D, "Кількість «обфускованих» символів; визначення потребує перевірки.", "url_num_encoded"),
    _C("ObfuscationRatio", _D, "Частка обфускованих символів; визначення потребує перевірки."),
    _C("NoOfLettersInURL", _D, "Кількість літер.", "url_num_letters"),
    _C("LetterRatioInURL", _D, "Частка літер.", "url_letter_ratio"),
    _C("NoOfDegitsInURL", _D, "Кількість цифр.", "url_num_digits"),
    _C("DegitRatioInURL", _D, "Частка цифр.", "url_digit_ratio"),
    _C("NoOfEqualsInURL", _D, "Кількість '='.", "url_num_equals"),
    _C("NoOfQMarkInURL", _D, "Кількість '?'.", "url_num_question"),
    _C("NoOfAmpersandInURL", _D, "Кількість '&'.", "url_num_ampersand"),
    _C("NoOfOtherSpecialCharsInURL", _D, "Інші спецсимволи; набір символів може відрізнятися від нашого.", "url_num_other_special"),
    _C("SpacialCharRatioInURL", _D, "Частка спецсимволів.", "url_special_ratio"),
    _C("IsHTTPS", _D, "Схема https.", "is_https"),
    _C("LineOfCode", _X, "Кількість рядків HTML -> потрібне завантаження сторінки."),
    _C("LargestLineLength", _X, "HTML."),
    _C("HasTitle", _X, "HTML <title>."),
    _C("Title", _X, "Заголовок сторінки."),
    _C("DomainTitleMatchScore", _X, "Потребує заголовка сторінки."),
    _C("URLTitleMatchScore", _X, "Потребує заголовка сторінки."),
    _C("HasFavicon", _X, "HTML/мережа."),
    _C("Robots", _X, "Вміст сторінки."),
    _C("IsResponsive", _X, "Вміст сторінки."),
    _C("NoOfURLRedirect", _X, "Потребує HTTP-запиту."),
    _C("NoOfSelfRedirect", _X, "Потребує HTTP-запиту."),
    _C("HasDescription", _X, "HTML meta."),
    _C("NoOfPopup", _X, "HTML/JS."),
    _C("NoOfiFrame", _X, "HTML."),
    _C("HasExternalFormSubmit", _X, "HTML-форми."),
    _C("HasSocialNet", _X, "Вміст сторінки."),
    _C("HasSubmitButton", _X, "HTML-форми."),
    _C("HasHiddenFields", _X, "HTML-форми."),
    _C("HasPasswordField", _X, "HTML-форми."),
    _C("Bank", _X, "Ключове слово у вмісті сторінки."),
    _C("Pay", _X, "Ключове слово у вмісті сторінки."),
    _C("Crypto", _X, "Ключове слово у вмісті сторінки."),
    _C("HasCopyrightInfo", _X, "Вміст сторінки."),
    _C("NoOfImage", _X, "HTML."),
    _C("NoOfCSS", _X, "HTML."),
    _C("NoOfJS", _X, "HTML."),
    _C("NoOfSelfRef", _X, "HTML-посилання."),
    _C("NoOfEmptyRef", _X, "HTML-посилання."),
    _C("NoOfExternalRef", _X, "HTML-посилання."),
    _C("label", Category.TARGET, "0 = phishing, 1 = legitimate (ІНВЕРСІЯ відносно звичної конвенції!)."),
)

COLUMN_BY_NAME: dict[str, ColumnInfo] = {c.name: c for c in COLUMNS}
DISPUTED_COLUMNS: tuple[str, ...] = tuple(c.name for c in COLUMNS if c.category is Category.DISPUTED)

URL_COLUMN = "URL"
LABEL_COLUMN = "label"
EXPECTED_N_COLUMNS = 56


def render_markdown() -> str:
    """Таблиця для docs/column_audit.md."""
    lines = [
        "# Класифікація стовпців PhiUSIIL",
        "",
        "> Складено за назвами стовпців і описом набору, **без перевірки на реальному CSV**.",
        "> Підтвердіть командою `python -m phishguard.data.audit_columns`.",
        "",
        "| Стовпець | Категорія | Примітка | Власна ознака |",
        "|---|---|---|---|",
    ]
    for c in COLUMNS:
        lines.append(f"| `{c.name}` | {c.category.value} | {c.note} | {('`' + c.own_feature + '`') if c.own_feature else ''} |")
    counts: dict[str, int] = {}
    for c in COLUMNS:
        counts[c.category.value] = counts.get(c.category.value, 0) + 1
    lines += ["", "Підсумок: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + f" (усього {len(COLUMNS)})", ""]
    return "\n".join(lines)
