# Таблиця ознак (згенеровано з `phishguard.features.extractor.FEATURES`)

Усі ознаки обчислюються лише з рядка URL. Мережеві запити не виконуються.
«Обґрунтування» — це **гіпотези**, які перевіряються експериментами (SHAP, абляції), а не доведені факти.

| № | Ознака | Тип | Група | Спосіб отримання | Обґрунтування |
|---|---|---|---|---|---|
| 1 | `url_length` | int | lexical_counts | len(normalized URL) | Довгі URL часто приховують домен у шляху/параметрах. |
| 2 | `url_num_letters` | int | lexical_counts | кількість літер | Базовий склад рядка. |
| 3 | `url_num_digits` | int | lexical_counts | кількість цифр 0-9 | Цифри в домені/шляху характерні для згенерованих адрес. |
| 4 | `url_letter_ratio` | float | lexical_counts | літери / довжина | Нормалізований склад. |
| 5 | `url_digit_ratio` | float | lexical_counts | цифри / довжина | Нормалізований склад. |
| 6 | `url_num_dots` | int | lexical_counts | кількість '.' | Багато крапок -> багато піддоменів / імітація домену. |
| 7 | `url_num_hyphens` | int | lexical_counts | кількість '-' | Дефіси в імітаціях брендів (paypal-secure). |
| 8 | `url_num_underscores` | int | lexical_counts | кількість '_' | Рідкісні в легітимних доменах. |
| 9 | `url_num_slashes` | int | lexical_counts | кількість '/' (включно зі схемою) | Глибина/структура адреси. |
| 10 | `url_num_question` | int | lexical_counts | кількість '?' | Наявність параметрів. |
| 11 | `url_num_equals` | int | lexical_counts | кількість '=' | Кількість пар ключ=значення. |
| 12 | `url_num_ampersand` | int | lexical_counts | кількість '&' | Кількість параметрів. |
| 13 | `url_num_at` | int | lexical_counts | кількість '@' | '@' може приховувати реальний хост за userinfo. |
| 14 | `url_num_percent` | int | lexical_counts | кількість '%' | Відсоткове кодування. |
| 15 | `url_num_hash` | int | lexical_counts | кількість '#' | Фрагмент. |
| 16 | `url_num_other_special` | int | lexical_counts | не літера/цифра і не з набору . - _ / ? = & @ % # : | Рідкісні спецсимволи. |
| 17 | `url_special_ratio` | float | lexical_counts | не-алфанумеричні символи / довжина | Нормалізована частка спецсимволів. |
| 18 | `url_num_uppercase` | int | lexical_counts | кількість великих літер | Регістр у шляху/параметрах. |
| 19 | `url_entropy` | float | lexical_counts | ентропія Шеннона символів URL | Випадково згенеровані рядки мають вищу ентропію. |
| 20 | `url_max_digit_run` | int | lexical_counts | найдовша послідовність цифр | Довгі числові ідентифікатори. |
| 21 | `url_num_encoded` | int | lexical_counts | кількість послідовностей %XX | Можливе маскування символів. |
| 22 | `url_has_non_ascii` | bool | lexical_counts | є символ з кодом > 127 | Юнікод/омогліфи. |
| 23 | `is_https` | bool | scheme | схема == https | Лише технічна властивість; сама по собі не доводить легітимності. Підозра на артефакт набору -> абляція. |
| 24 | `host_length` | int | host | len(host) | Довжина імені хоста. |
| 25 | `host_is_ip` | bool | host | хост — коректна IPv4/IPv6 адреса | Прямі IP замість доменів. |
| 26 | `host_ip_nonstandard` | bool | host | хост у вигляді десяткового/hex/скороченого IP | Обфускація IP. |
| 27 | `host_num_labels` | int | host | кількість міток, розділених '.' | Структура імені хоста. |
| 28 | `host_num_subdomains` | int | host | кількість міток ліворуч від зареєстрованого домену | Глибокі піддомени імітують бренди. |
| 29 | `host_num_hyphens` | int | host | кількість '-' у хості | Дефіси в імені хоста. |
| 30 | `host_num_digits` | int | host | кількість цифр у хості | Цифри в імені хоста. |
| 31 | `host_digit_ratio` | float | host | цифри / довжина хоста | Нормалізована частка цифр. |
| 32 | `host_has_punycode` | bool | host | є мітка з префіксом xn-- | IDN/омогліфні домени. |
| 33 | `host_has_non_ascii` | bool | host | хост містить не-ASCII | IDN у нетрансформованому вигляді. |
| 34 | `host_max_label_length` | int | host | довжина найдовшої мітки | Аномально довгі мітки. |
| 35 | `host_entropy` | float | host | ентропія Шеннона хоста | Згенеровані (DGA-подібні) імена. |
| 36 | `host_has_www` | bool | host | хост починається з 'www.' | Службовий префікс. |
| 37 | `has_userinfo` | bool | host | є 'user[:pass]@' перед хостом | Прийом із маскуванням хоста. |
| 38 | `has_nondefault_port` | bool | host | явний порт, відмінний від 80/443 | Нестандартні порти. |
| 39 | `tld` | category | domain | публічний суфікс (PSL), напр. 'com', 'co.uk'; 'none' якщо відсутній/IP | Розподіл суфіксів різний у класів; категоріальна ознака CatBoost. |
| 40 | `tld_length` | int | domain | довжина публічного суфікса | Довжина суфікса. |
| 41 | `domain_label_length` | int | domain | довжина мітки зареєстрованого домену (без суфікса) | Довжина власне імені домену. |
| 42 | `domain_num_hyphens` | int | domain | кількість '-' у мітці домену | Дефіси в імені домену. |
| 43 | `domain_num_digits` | int | domain | кількість цифр у мітці домену | Цифри в імені домену. |
| 44 | `path_length` | int | path | len(path) | Довжина шляху. |
| 45 | `path_depth` | int | path | кількість непорожніх сегментів шляху | Глибина шляху (у PhiUSIIL можливе зміщення: див. аудит). |
| 46 | `path_max_segment_length` | int | path | довжина найдовшого сегмента | Довгі згенеровані сегменти. |
| 47 | `path_entropy` | float | path | ентропія Шеннона шляху | Випадкові токени у шляху. |
| 48 | `path_has_double_slash` | bool | path | '//' у шляху | Приховані перенаправлення/некоректні шляхи. |
| 49 | `query_length` | int | query | len(query) | Довжина параметрів. |
| 50 | `query_num_params` | int | query | кількість непорожніх фрагментів між '&' або ';' | Кількість параметрів. |
| 51 | `fragment_length` | int | query | len(fragment) | Довжина фрагмента. |
| 52 | `kw_host` | int | keywords | кількість різних слів із SUSPICIOUS_TOKENS у хості | Службові слова в імені хоста. |
| 53 | `kw_path_query` | int | keywords | кількість різних слів із SUSPICIOUS_TOKENS у шляху+параметрах | Службові слова у шляху. |
