"""Генерує docs/feature_table.md із реєстру FEATURES.

    python -m phishguard.features.describe
"""

from __future__ import annotations

from pathlib import Path

from phishguard.features.extractor import FEATURES


def render_markdown() -> str:
    lines = [
        "# Таблиця ознак (згенеровано з `phishguard.features.extractor.FEATURES`)",
        "",
        "Усі ознаки обчислюються лише з рядка URL. Мережеві запити не виконуються.",
        "«Обґрунтування» — це **гіпотези**, які перевіряються експериментами (SHAP, абляції), а не доведені факти.",
        "",
        "| № | Ознака | Тип | Група | Спосіб отримання | Обґрунтування |",
        "|---|---|---|---|---|---|",
    ]
    for i, f in enumerate(FEATURES, 1):
        lines.append(f"| {i} | `{f.name}` | {f.dtype} | {f.group} | {f.method} | {f.rationale} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    out = Path("docs/feature_table.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(), encoding="utf-8")
    print(f"written {out} ({len(FEATURES)} features)")


if __name__ == "__main__":
    main()
