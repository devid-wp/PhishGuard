# Аудит feature pipeline

Дата: 2026-11-24. Тест-вибірка (`split=test`) у цьому аудиті **не читалась**. Висновки підтверджені виконанням коду, а не лише документацією.

## Шлях даних (фактичний код)

1. `data/prepare.py::load_raw` читає з CSV лише `URL`, `label` і чотири «спірні» довідкові стовпці (`URLSimilarityIndex`, `URLCharProb`, `CharContinuationRate`, `TLDLegitimateProb`). Решта 50 стовпців (HTML, `Title`, `Domain`, `FILENAME` тощо) далі не використовується.
2. `is_phishing = 1 - label` (`prepare.py:73`, з assert).
3. `build_feature_table`: для кожного URL `normalize_url` → `features_from_parsed` (`features/extractor.py`). Функція приймає лише розібраний рядок URL; мережі немає (tldextract в офлайн-режимі з вбудованим PSL). Додатково рахуються `_dedup_key` і `group` (реєстрований домен за PSL з приватними суфіксами).
4. Довідкові стовпці перейменовуються в `ref__*` і лежать у parquet **лише для аудиту**.
5. Дедуплікація за нормалізованим ключем (конфлікт міток → усі рядки ключа видаляються), потім `assign_splits`: StratifiedGroupKFold(20) за `group`; 14/2/2/2 фолдів → train/val/calib/test.
6. `train.py::prepare_training_inputs`: parquet читається з фільтром `split != test`; `active_feature_names(exclude_groups, exclude_features)` → список ознак = `FEATURE_NAMES` (53); явний `raise`, якщо будь-яка назва починається з `ref__`; `cat_features = [tld]`; `Pool(frame[feature_names], label=is_phishing, cat_features=[tld])`.

## Перевірки виконанням

| Перевірка | Результат |
|---|---|
| Ознаки, які CatBoost фактично отримав (`model.feature_names_`, експеримент A) | рівно 53 = `FEATURE_NAMES`; `ref__*`, `url`, `group`, `split`, `row_id`, `is_phishing` не входять |
| Відтворення ознак з рядка `url`: випадкові 3000 рядків train/val, `extract_features(url)` vs parquet | 0 розбіжностей із 159 000 значень |
| Групи доменів між train/val/calib/test | 0 спільних (також повторна перевірка в `assert_groups_disjoint`) |
| `Title`, `FILENAME`, `Domain`, HTML-ознаки, ідентифікатори в parquet | відсутні (є лише `url`, `group` як службові) |
| `URLSimilarityIndex` | лише `ref__URLSimilarityIndex` у parquet; однознакова AUC 0,996 (позначено flag_review); у модель не потрапляє |

## Таблиця 53 ознак

`URL-only` = обчислюється лише з рядка URL (перевірено кодом і відтворенням). `used_by_model` — за `feature_names_` фактично навченої моделі. Колонка importance — PredictionValuesChange у експерименті A (усі 53 ознаки, train).

| # | feature | source (код) | URL-only | used_by_model | importance A (PVC, %) | decision |
|---|---|---|---|---|---|---|
| 1 | `url_length` | extractor.py: lexical_counts, len(normalized URL) | да | да | 0.69 | оставить |
| 2 | `url_num_letters` | extractor.py: lexical_counts, кількість літер | да | да | 0.39 | оставить |
| 3 | `url_num_digits` | extractor.py: lexical_counts, кількість цифр 0-9 | да | да | 0.14 | оставить |
| 4 | `url_letter_ratio` | extractor.py: lexical_counts, літери / довжина | да | да | 0.42 | оставить |
| 5 | `url_digit_ratio` | extractor.py: lexical_counts, цифри / довжина | да | да | 0.14 | оставить |
| 6 | `url_num_dots` | extractor.py: lexical_counts, кількість '.' | да | да | 0.10 | оставить |
| 7 | `url_num_hyphens` | extractor.py: lexical_counts, кількість '-' | да | да | 0.14 | оставить |
| 8 | `url_num_underscores` | extractor.py: lexical_counts, кількість '_' | да | да | 0.00 | оставить |
| 9 | `url_num_slashes` | extractor.py: lexical_counts, кількість '/' (включно зі схемою) | да | да | 4.37 | оставить; shortcut-кандидат (см. shortcut_bias_analysis.md), не удалять без решения автора |
| 10 | `url_num_question` | extractor.py: lexical_counts, кількість '?' | да | да | 0.00 | оставить |
| 11 | `url_num_equals` | extractor.py: lexical_counts, кількість '=' | да | да | 0.00 | оставить |
| 12 | `url_num_ampersand` | extractor.py: lexical_counts, кількість '&' | да | да | 0.00 | оставить |
| 13 | `url_num_at` | extractor.py: lexical_counts, кількість '@' | да | да | 0.00 | оставить |
| 14 | `url_num_percent` | extractor.py: lexical_counts, кількість '%' | да | да | 0.00 | оставить |
| 15 | `url_num_hash` | extractor.py: lexical_counts, кількість '#' | да | да | 0.00 | оставить |
| 16 | `url_num_other_special` | extractor.py: lexical_counts, не літера/цифра і не з набору . - _ / ? = & @ % # : | да | да | 0.00 | оставить |
| 17 | `url_special_ratio` | extractor.py: lexical_counts, не-алфанумеричні символи / довжина | да | да | 0.51 | оставить |
| 18 | `url_num_uppercase` | extractor.py: lexical_counts, кількість великих літер | да | да | 0.00 | оставить |
| 19 | `url_entropy` | extractor.py: lexical_counts, ентропія Шеннона символів URL | да | да | 1.32 | оставить |
| 20 | `url_max_digit_run` | extractor.py: lexical_counts, найдовша послідовність цифр | да | да | 0.03 | оставить |
| 21 | `url_num_encoded` | extractor.py: lexical_counts, кількість послідовностей %XX | да | да | 0.00 | оставить |
| 22 | `url_has_non_ascii` | extractor.py: lexical_counts, є символ з кодом > 127 | да | да | 0.00 | оставить |
| 23 | `is_https` | extractor.py: scheme, схема == https | да | да | 75.04 | оставить; shortcut-кандидат (см. shortcut_bias_analysis.md), не удалять без решения автора |
| 24 | `host_length` | extractor.py: host, len(host) | да | да | 0.18 | оставить |
| 25 | `host_is_ip` | extractor.py: host, хост — коректна IPv4/IPv6 адреса | да | да | 0.00 | оставить |
| 26 | `host_ip_nonstandard` | extractor.py: host, хост у вигляді десяткового/hex/скороченого IP | да | да | 0.00 | оставить |
| 27 | `host_num_labels` | extractor.py: host, кількість міток, розділених '.' | да | да | 0.23 | оставить |
| 28 | `host_num_subdomains` | extractor.py: host, кількість міток ліворуч від зареєстрованого домену | да | да | 0.61 | оставить |
| 29 | `host_num_hyphens` | extractor.py: host, кількість '-' у хості | да | да | 0.21 | оставить |
| 30 | `host_num_digits` | extractor.py: host, кількість цифр у хості | да | да | 0.11 | оставить |
| 31 | `host_digit_ratio` | extractor.py: host, цифри / довжина хоста | да | да | 0.11 | оставить |
| 32 | `host_has_punycode` | extractor.py: host, є мітка з префіксом xn-- | да | да | 0.00 | оставить |
| 33 | `host_has_non_ascii` | extractor.py: host, хост містить не-ASCII | да | да | 0.00 | оставить |
| 34 | `host_max_label_length` | extractor.py: host, довжина найдовшої мітки | да | да | 0.26 | оставить |
| 35 | `host_entropy` | extractor.py: host, ентропія Шеннона хоста | да | да | 0.72 | оставить |
| 36 | `host_has_www` | extractor.py: host, хост починається з 'www.' | да | да | 5.75 | оставить; shortcut-кандидат (см. shortcut_bias_analysis.md), не удалять без решения автора |
| 37 | `has_userinfo` | extractor.py: host, є 'user[:pass]@' перед хостом | да | да | 0.00 | оставить |
| 38 | `has_nondefault_port` | extractor.py: host, явний порт, відмінний від 80/443 | да | да | 0.00 | оставить |
| 39 | `tld` | extractor.py: domain, публічний суфікс (PSL), напр. 'com', 'co.uk'; 'none' якщо відсутній/IP | да | да | 2.52 | оставить |
| 40 | `tld_length` | extractor.py: domain, довжина публічного суфікса | да | да | 0.69 | оставить |
| 41 | `domain_label_length` | extractor.py: domain, довжина мітки зареєстрованого домену (без суфікса) | да | да | 0.69 | оставить |
| 42 | `domain_num_hyphens` | extractor.py: domain, кількість '-' у мітці домену | да | да | 0.12 | оставить |
| 43 | `domain_num_digits` | extractor.py: domain, кількість цифр у мітці домену | да | да | 0.19 | оставить |
| 44 | `path_length` | extractor.py: path, len(path) | да | да | 4.10 | оставить; shortcut-кандидат (см. shortcut_bias_analysis.md), не удалять без решения автора |
| 45 | `path_depth` | extractor.py: path, кількість непорожніх сегментів шляху | да | да | 0.00 | оставить |
| 46 | `path_max_segment_length` | extractor.py: path, довжина найдовшого сегмента | да | да | 0.00 | оставить |
| 47 | `path_entropy` | extractor.py: path, ентропія Шеннона шляху | да | да | 0.04 | оставить |
| 48 | `path_has_double_slash` | extractor.py: path, '//' у шляху | да | да | 0.00 | оставить |
| 49 | `query_length` | extractor.py: query, len(query) | да | да | 0.00 | оставить |
| 50 | `query_num_params` | extractor.py: query, кількість непорожніх фрагментів між '&' або ';' | да | да | 0.00 | оставить |
| 51 | `fragment_length` | extractor.py: query, len(fragment) | да | да | 0.00 | оставить |
| 52 | `kw_host` | extractor.py: keywords, кількість різних слів із SUSPICIOUS_TOKENS у хості | да | да | 0.18 | оставить |
| 53 | `kw_path_query` | extractor.py: keywords, кількість різних слів із SUSPICIOUS_TOKENS у шляху+параметрах | да | да | 0.00 | оставить |

## Знахідки

**Прямого витоку (HTML/мітка/ідентифікатор/`ref__*`) не виявлено.** Усі 53 ознаки обчислюються з рядка URL.

**Проблема рівня даних, а не коду — артефакт набору (shortcut):** у train 100 % легітимних URL мають вигляд `https://www.<host>` без `/`, шляху і query (`url_length − host_length = 8` для 100 %), тоді як лише 0,77 % фішингових URL (521 з 67 682) мають такий профіль. Тобто клас у PhiUSIIL значною мірою кодується «формою» рядка, а не змістом. Це поширюється на багато ознак (`is_https`, `host_has_www`, `url_num_slashes`, `path_length`, `path_*`, `query_*`, а також `url_length`/`host_length` як їхні проксі). Деталі й експерименти: `docs/shortcut_bias_analysis.md`.

**Дрібні зауваження:** ознаки `host_ip_nonstandard` і `host_has_non_ascii` константні в train (за `audit.json`); вони нічого не додають, але й не шкодять. `calib` завантажується в `prepare_training_inputs`, але в експериментах не використовувався.

## Пропозиція (не застосовувалась)

Жодних змін коду без вашого рішення. Варіанти: (1) залишити ознаки й чесно позначити, що метрики на PhiUSIIL оптимістичні; (2) додати зовнішній валідаційний набір (інше джерело URL) для тесту без шортката; (3) окремо звітувати метрики для зрізу «фішинг, схожий на легітимний профіль» (див. аналіз). Видаляти чотири ознаки не варто: аблація показала, що це не усуває проблему.
