"""Єдиний модуль вилучення ознак із сирого URL.

Той самий код використовується під час підготовки даних (навчання) і в API,
тому розбіжності між навчанням і застосуванням (training-serving skew) виключені.

Єдине джерело правди — реєстр FEATURES. Таблиця ознак у docs/feature_table.md
генерується з нього (`python -m phishguard.features.describe`).
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Final

import tldextract

from phishguard.features.normalize import ParsedURL, normalize_url, strip_www_prefix

# Офлайн-режим: порожній suffix_list_urls => вбудований знімок Public Suffix List, без мережі.
_ICANN = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
_PRIVATE = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)

_DIGITS: Final = frozenset("0123456789")
_COUNTED: Final = ".-_/?=&@%#:"
_NONSTD_IP_RE = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}$")
_ENCODED_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_DIGIT_RUN_RE = re.compile(r"[0-9]+")

# Гіпотеза: службові слова, типові для соціальної інженерії. Це НЕ список брендів і не
# зовнішні дані. Внесок групи перевіряється абляцією (exclude_groups: [keywords]).
SUSPICIOUS_TOKENS: Final = (
    "login", "signin", "logon", "verify", "validate", "secure", "security", "account",
    "update", "confirm", "password", "banking", "wallet", "support", "billing", "invoice",
    "webscr", "suspend", "unlock", "recover",
)

CATEGORICAL_FEATURES: Final = ("tld",)

# Ознаки, що за strip_www=True стають константою (і мають бути виключені з моделі).
WWW_FEATURES: Final = ("host_has_www",)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str      # int | float | bool(0/1) | category
    group: str
    method: str     # як отримується (з рядка URL)
    rationale: str  # навіщо (гіпотеза, а не доведений факт)


def _f(name: str, dtype: str, group: str, method: str, rationale: str) -> FeatureSpec:
    return FeatureSpec(name, dtype, group, method, rationale)


FEATURES: Final[tuple[FeatureSpec, ...]] = (
    # --- lexical_counts: склад усього рядка URL ---
    _f("url_length", "int", "lexical_counts", "len(normalized URL)", "Довгі URL часто приховують домен у шляху/параметрах."),
    _f("url_num_letters", "int", "lexical_counts", "кількість літер", "Базовий склад рядка."),
    _f("url_num_digits", "int", "lexical_counts", "кількість цифр 0-9", "Цифри в домені/шляху характерні для згенерованих адрес."),
    _f("url_letter_ratio", "float", "lexical_counts", "літери / довжина", "Нормалізований склад."),
    _f("url_digit_ratio", "float", "lexical_counts", "цифри / довжина", "Нормалізований склад."),
    _f("url_num_dots", "int", "lexical_counts", "кількість '.'", "Багато крапок -> багато піддоменів / імітація домену."),
    _f("url_num_hyphens", "int", "lexical_counts", "кількість '-'", "Дефіси в імітаціях брендів (paypal-secure)."),
    _f("url_num_underscores", "int", "lexical_counts", "кількість '_'", "Рідкісні в легітимних доменах."),
    _f("url_num_slashes", "int", "lexical_counts", "кількість '/' (включно зі схемою)", "Глибина/структура адреси."),
    _f("url_num_question", "int", "lexical_counts", "кількість '?'", "Наявність параметрів."),
    _f("url_num_equals", "int", "lexical_counts", "кількість '='", "Кількість пар ключ=значення."),
    _f("url_num_ampersand", "int", "lexical_counts", "кількість '&'", "Кількість параметрів."),
    _f("url_num_at", "int", "lexical_counts", "кількість '@'", "'@' може приховувати реальний хост за userinfo."),
    _f("url_num_percent", "int", "lexical_counts", "кількість '%'", "Відсоткове кодування."),
    _f("url_num_hash", "int", "lexical_counts", "кількість '#'", "Фрагмент."),
    _f("url_num_other_special", "int", "lexical_counts", "не літера/цифра і не з набору . - _ / ? = & @ % # :", "Рідкісні спецсимволи."),
    _f("url_special_ratio", "float", "lexical_counts", "не-алфанумеричні символи / довжина", "Нормалізована частка спецсимволів."),
    _f("url_num_uppercase", "int", "lexical_counts", "кількість великих літер", "Регістр у шляху/параметрах."),
    _f("url_entropy", "float", "lexical_counts", "ентропія Шеннона символів URL", "Випадково згенеровані рядки мають вищу ентропію."),
    _f("url_max_digit_run", "int", "lexical_counts", "найдовша послідовність цифр", "Довгі числові ідентифікатори."),
    _f("url_num_encoded", "int", "lexical_counts", "кількість послідовностей %XX", "Можливе маскування символів."),
    _f("url_has_non_ascii", "bool", "lexical_counts", "є символ з кодом > 127", "Юнікод/омогліфи."),
    # --- scheme ---
    _f("is_https", "bool", "scheme", "схема == https", "Лише технічна властивість; сама по собі не доводить легітимності. Підозра на артефакт набору -> абляція."),
    # --- host ---
    _f("host_length", "int", "host", "len(host)", "Довжина імені хоста."),
    _f("host_is_ip", "bool", "host", "хост — коректна IPv4/IPv6 адреса", "Прямі IP замість доменів."),
    _f("host_ip_nonstandard", "bool", "host", "хост у вигляді десяткового/hex/скороченого IP", "Обфускація IP."),
    _f("host_num_labels", "int", "host", "кількість міток, розділених '.'", "Структура імені хоста."),
    _f("host_num_subdomains", "int", "host", "кількість міток ліворуч від зареєстрованого домену", "Глибокі піддомени імітують бренди."),
    _f("host_num_hyphens", "int", "host", "кількість '-' у хості", "Дефіси в імені хоста."),
    _f("host_num_digits", "int", "host", "кількість цифр у хості", "Цифри в імені хоста."),
    _f("host_digit_ratio", "float", "host", "цифри / довжина хоста", "Нормалізована частка цифр."),
    _f("host_has_punycode", "bool", "host", "є мітка з префіксом xn--", "IDN/омогліфні домени."),
    _f("host_has_non_ascii", "bool", "host", "хост містить не-ASCII", "IDN у нетрансформованому вигляді."),
    _f("host_max_label_length", "int", "host", "довжина найдовшої мітки", "Аномально довгі мітки."),
    _f("host_entropy", "float", "host", "ентропія Шеннона хоста", "Згенеровані (DGA-подібні) імена."),
    _f("host_has_www", "bool", "host", "хост починається з 'www.'", "Службовий префікс."),
    _f("has_userinfo", "bool", "host", "є 'user[:pass]@' перед хостом", "Прийом із маскуванням хоста."),
    _f("has_nondefault_port", "bool", "host", "явний порт, відмінний від 80/443", "Нестандартні порти."),
    # --- domain: зареєстрований домен за Public Suffix List (офлайн-знімок) ---
    _f("tld", "category", "domain", "публічний суфікс (PSL), напр. 'com', 'co.uk'; 'none' якщо відсутній/IP", "Розподіл суфіксів різний у класів; категоріальна ознака CatBoost."),
    _f("tld_length", "int", "domain", "довжина публічного суфікса", "Довжина суфікса."),
    _f("domain_label_length", "int", "domain", "довжина мітки зареєстрованого домену (без суфікса)", "Довжина власне імені домену."),
    _f("domain_num_hyphens", "int", "domain", "кількість '-' у мітці домену", "Дефіси в імені домену."),
    _f("domain_num_digits", "int", "domain", "кількість цифр у мітці домену", "Цифри в імені домену."),
    # --- path ---
    _f("path_length", "int", "path", "len(path)", "Довжина шляху."),
    _f("path_depth", "int", "path", "кількість непорожніх сегментів шляху", "Глибина шляху (у PhiUSIIL можливе зміщення: див. аудит)."),
    _f("path_max_segment_length", "int", "path", "довжина найдовшого сегмента", "Довгі згенеровані сегменти."),
    _f("path_entropy", "float", "path", "ентропія Шеннона шляху", "Випадкові токени у шляху."),
    _f("path_has_double_slash", "bool", "path", "'//' у шляху", "Приховані перенаправлення/некоректні шляхи."),
    # --- query ---
    _f("query_length", "int", "query", "len(query)", "Довжина параметрів."),
    _f("query_num_params", "int", "query", "кількість непорожніх фрагментів між '&' або ';'", "Кількість параметрів."),
    _f("fragment_length", "int", "query", "len(fragment)", "Довжина фрагмента."),
    # --- keywords ---
    _f("kw_host", "int", "keywords", "кількість різних слів із SUSPICIOUS_TOKENS у хості", "Службові слова в імені хоста."),
    _f("kw_path_query", "int", "keywords", "кількість різних слів із SUSPICIOUS_TOKENS у шляху+параметрах", "Службові слова у шляху."),
)

FEATURE_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in FEATURES)
FEATURE_GROUPS: Final[dict[str, str]] = {f.name: f.group for f in FEATURES}


def active_feature_names(
    exclude_groups: list[str] | tuple[str, ...] = (),
    exclude_features: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Імена ознак після виключення груп/окремих ознак (для абляцій)."""
    known_groups = set(FEATURE_GROUPS.values())
    bad = [g for g in exclude_groups if g not in known_groups]
    bad += [f for f in exclude_features if f not in FEATURE_GROUPS]
    if bad:
        raise ValueError(f"unknown groups/features in exclusion lists: {bad}")
    return [
        n for n in FEATURE_NAMES
        if FEATURE_GROUPS[n] not in exclude_groups and n not in exclude_features
    ]


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def _ip_kind(host: str) -> tuple[bool, bool]:
    """(стандартний IP, нестандартний числовий IP)."""
    try:
        ipaddress.ip_address(host)
        return True, False
    except ValueError:
        pass
    return False, bool(_NONSTD_IP_RE.match(host))


def _count_tokens(text: str) -> int:
    low = text.lower()
    return sum(1 for tok in SUSPICIOUS_TOKENS if tok in low)


def features_from_parsed(p: ParsedURL, *, strip_www: bool = False) -> dict[str, float | int | str]:
    """Обчислює повний вектор ознак із розібраного URL (порядок = FEATURE_NAMES).

    strip_www=True: перед обчисленням прибирає ведущий 'www.' (див. strip_www_prefix), тож
    `https://www.x.com` і `https://x.com` дають однаковий вектор, а host_has_www завжди 0.
    Опція має бути однаковою при підготовці даних і на інференсі (зберігається в бандлі).
    """
    if strip_www:
        p = strip_www_prefix(p)
    u = p.normalized
    n = len(u)
    host = p.host
    hn = len(host)

    letters = sum(c.isalpha() for c in u)
    digits = sum(c in _DIGITS for c in u)
    non_alnum = sum(not c.isalnum() for c in u)
    other_special = sum((not c.isalnum()) and c not in _COUNTED for c in u)

    is_ip, ip_nonstd = _ip_kind(host)
    labels = host.split(".")
    if is_ip or ip_nonstd:
        tld, sub_n, domain_label = "none", 0, host
    else:
        ext = _ICANN(host)
        tld = ext.suffix.lower() or "none"
        sub_n = len(ext.subdomain.split(".")) if ext.subdomain else 0
        domain_label = ext.domain or host

    segments = [s for s in p.path.split("/") if s]
    params = [q for q in re.split(r"[&;]", p.query) if q] if p.query else []
    default_port = 443 if p.scheme == "https" else 80
    host_digits = sum(c in _DIGITS for c in host)

    row: dict[str, float | int | str] = {
        "url_length": n,
        "url_num_letters": letters,
        "url_num_digits": digits,
        "url_letter_ratio": letters / n,
        "url_digit_ratio": digits / n,
        "url_num_dots": u.count("."),
        "url_num_hyphens": u.count("-"),
        "url_num_underscores": u.count("_"),
        "url_num_slashes": u.count("/"),
        "url_num_question": u.count("?"),
        "url_num_equals": u.count("="),
        "url_num_ampersand": u.count("&"),
        "url_num_at": u.count("@"),
        "url_num_percent": u.count("%"),
        "url_num_hash": u.count("#"),
        "url_num_other_special": other_special,
        "url_special_ratio": non_alnum / n,
        "url_num_uppercase": sum(c.isupper() for c in u),
        "url_entropy": _entropy(u),
        "url_max_digit_run": max((len(m) for m in _DIGIT_RUN_RE.findall(u)), default=0),
        "url_num_encoded": len(_ENCODED_RE.findall(u)),
        "url_has_non_ascii": int(any(ord(c) > 127 for c in u)),
        "is_https": int(p.scheme == "https"),
        "host_length": hn,
        "host_is_ip": int(is_ip),
        "host_ip_nonstandard": int(ip_nonstd),
        "host_num_labels": len(labels),
        "host_num_subdomains": sub_n,
        "host_num_hyphens": host.count("-"),
        "host_num_digits": host_digits,
        "host_digit_ratio": host_digits / hn,
        "host_has_punycode": int(any(lb.startswith("xn--") for lb in labels)),
        "host_has_non_ascii": int(any(ord(c) > 127 for c in host)),
        "host_max_label_length": max(len(lb) for lb in labels),
        "host_entropy": _entropy(host),
        "host_has_www": int(host.startswith("www.")),
        "has_userinfo": int(bool(p.userinfo)),
        "has_nondefault_port": int(p.port is not None and p.port != default_port),
        "tld": tld,
        "tld_length": 0 if tld == "none" else len(tld),
        "domain_label_length": len(domain_label),
        "domain_num_hyphens": domain_label.count("-"),
        "domain_num_digits": sum(c in _DIGITS for c in domain_label),
        "path_length": len(p.path),
        "path_depth": len(segments),
        "path_max_segment_length": max((len(s) for s in segments), default=0),
        "path_entropy": _entropy(p.path),
        "path_has_double_slash": int("//" in p.path),
        "query_length": len(p.query),
        "query_num_params": len(params),
        "fragment_length": len(p.fragment),
        "kw_host": _count_tokens(host),
        "kw_path_query": _count_tokens(p.path + "?" + p.query),
    }
    return {name: row[name] for name in FEATURE_NAMES}


def extract_features(url: object, *, max_length: int = 2048, strip_www: bool = False) -> dict[str, float | int | str]:
    """Нормалізує URL і повертає вектор ознак. Кидає InvalidURLError для поганого входу."""
    return features_from_parsed(normalize_url(url, max_length=max_length), strip_www=strip_www)


def dedup_key(p: ParsedURL) -> str:
    """Ключ для пошуку дублікатів: ігнорує схему, userinfo, фрагмент, 'www.' і кінцевий '/'.

    Регістр шляху та параметри зберігаються (вони можуть мати значення).
    """
    host = p.host[4:] if p.host.startswith("www.") else p.host
    port = f":{p.port}" if p.port is not None else ""
    query = f"?{p.query}" if p.query else ""
    return f"{host}{port}{p.path.rstrip('/')}{query}"


def group_key(p: ParsedURL) -> str:
    """Ключ групи для групового розбиття: зареєстрований домен з урахуванням приватних
    суфіксів PSL (щоб `a.github.io` і `b.github.io` були різними групами).
    IP-хости — самі собою."""
    is_ip, ip_nonstd = _ip_kind(p.host)
    if is_ip or ip_nonstd:
        return p.host
    ext = _PRIVATE(p.host)
    if ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower() if ext.domain else ext.suffix.lower()
    return ext.domain.lower() or p.host
