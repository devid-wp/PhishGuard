"""Перевірка, нормалізація та розбір рядка URL.

Модуль НІКОЛИ не звертається до мережі: ні DNS, ні HTTP. Увесь аналіз — це
обробка рядка.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

ALLOWED_SCHEMES = ("http", "https")

_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*)://")
# "javascript:...", "mailto:..." тощо; "host:8080/..." (порт) сюди не потрапляє.
_OPAQUE_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:(?!\d+(?:[/?#]|$))")


class InvalidURLError(ValueError):
    """URL не можна проаналізувати. `reason` — стабільний машинний код."""

    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason


class UnsupportedSchemeError(InvalidURLError):
    """Схема, відмінна від http/https."""

    def __init__(self, scheme: str) -> None:
        super().__init__("unsupported_scheme", f"unsupported scheme: {scheme!r}")


@dataclass(frozen=True)
class ParsedURL:
    """Результат розбору. Усі поля — рядки/числа, жодних мережевих даних."""

    original: str
    normalized: str       # scheme://<решта введеного рядка без змін>
    scheme: str
    scheme_assumed: bool  # True, якщо схему не вказано й додано default_scheme
    userinfo: str
    host: str             # нижній регістр, без крапки наприкінці, без [] для IPv6
    port: int | None
    path: str
    query: str
    fragment: str


_NETLOC_END_RE = re.compile(r"[/?#]")


def strip_www_prefix(p: ParsedURL) -> ParsedURL:
    """Канонізація хоста: прибирає ведущий службовий префікс 'www.' з хоста І з рядка
    `normalized` (щоб посимвольні ознаки URL теж не бачили префікс).

    Навіщо: у PhiUSIIL 100 % легітимних URL мають 'www.', тому префікс стає ярликом
    (shortcut) мітки; див. docs/www_shortcut_analysis.md. Хост 'www' без решти, IP та
    хости, де після префікса нічого не лишається, не змінюються.
    """
    host = p.host
    if not host.startswith("www.") or len(host) <= 4:
        return p
    prefix = f"{p.scheme}://"
    rest = p.normalized[len(prefix):]
    m = _NETLOC_END_RE.search(rest)
    netloc_end = m.start() if m else len(rest)
    host_start = rest.rfind("@", 0, netloc_end) + 1  # 0, якщо userinfo немає
    if rest[host_start:host_start + 4].lower() != "www.":  # напр. IPv6/незвичний запис — не чіпаємо
        return p
    rest = rest[:host_start] + rest[host_start + 4:]
    return replace(p, normalized=prefix + rest, host=host[4:])


def normalize_url(raw: object, *, max_length: int = 2048, default_scheme: str = "http") -> ParsedURL:
    """Перевіряє й розбирає URL.

    Правила:
      * пробіли по краях обрізаються; внутрішні пробіли/керуючі символи -> помилка;
      * схема має бути http/https; відсутню схему доповнюємо `default_scheme`
        і ставимо `scheme_assumed=True` (споживач має попередити користувача);
      * текст після схеми не змінюється (регістр шляху, %-кодування збережено),
        щоб посимвольні ознаки були однаковими при навчанні й на інференсі;
      * хост окремо нижнього регістру, без кінцевої крапки.

    Raises:
        InvalidURLError: порожній/задовгий/некоректний рядок або відсутній хост.
        UnsupportedSchemeError: схема не http/https.
    """
    if not isinstance(raw, str):
        raise InvalidURLError("not_a_string")
    text = raw.strip()
    if not text:
        raise InvalidURLError("empty")
    if len(text) > max_length:
        raise InvalidURLError("too_long", f"URL longer than {max_length} characters")
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in text):
        raise InvalidURLError("invalid_characters", "whitespace or control characters inside URL")

    match = _SCHEME_RE.match(text)
    if match:
        scheme = match.group(1).lower()
        if scheme not in ALLOWED_SCHEMES:
            raise UnsupportedSchemeError(scheme)
        rest = text[match.end():]
        assumed = False
    else:
        opaque = _OPAQUE_SCHEME_RE.match(text)
        if opaque:
            raise UnsupportedSchemeError(text.split(":", 1)[0].lower())
        rest = text[2:] if text.startswith("//") else text
        scheme = default_scheme
        assumed = True

    try:
        parts = urlsplit(f"{scheme}://{rest}")
        host = parts.hostname
        port = parts.port
    except ValueError as exc:  # напр. некоректний IPv6 або порт
        raise InvalidURLError("malformed", str(exc)) from exc

    host = (host or "").rstrip(".")
    if not host:
        raise InvalidURLError("missing_host")

    netloc = parts.netloc
    userinfo = netloc.rpartition("@")[0] if "@" in netloc else ""

    return ParsedURL(
        original=raw,
        normalized=f"{scheme}://{rest}",
        scheme=scheme,
        scheme_assumed=assumed,
        userinfo=userinfo,
        host=host,
        port=port,
        path=parts.path,
        query=parts.query,
        fragment=parts.fragment,
    )
