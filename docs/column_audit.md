# Класифікація стовпців PhiUSIIL

> Складено за назвами стовпців і описом набору, **без перевірки на реальному CSV**.
> Підтвердіть командою `python -m phishguard.data.audit_columns`.

| Стовпець | Категорія | Примітка | Власна ознака |
|---|---|---|---|
| `FILENAME` | id | Ідентифікатор файлу; не ознака. Може кодувати порядок збору -> не використовувати. |  |
| `URL` | raw_url | Сирий URL; єдине джерело для власного вилучення ознак. |  |
| `URLLength` | url_derived | Довжина URL; визначення (з/без схеми) перевірити. | `url_length` |
| `Domain` | url_derived | Хост із URL. | `host_length` |
| `DomainLength` | url_derived | Довжина хоста. | `host_length` |
| `IsDomainIP` | url_derived | Хост — IP-адреса. | `host_is_ip` |
| `TLD` | url_derived | Суфікс; може відрізнятись від нашого публічного суфікса (PSL). | `tld` |
| `URLSimilarityIndex` | disputed | Індекс подібності до еталонного URL; алгоритм і еталон не відомі -> можливе використання зовнішнього знання/міток. |  |
| `CharContinuationRate` | disputed | Показник «неперервності» символів; точне визначення потребує перевірки. |  |
| `TLDLegitimateProb` | disputed | Ймовірність легітимності TLD, ймовірно оцінена на корпусі -> ризик витоку мітки. |  |
| `URLCharProb` | disputed | Імовірнісна оцінка символів URL, ймовірно на корпусі -> ризик витоку. |  |
| `TLDLength` | url_derived | Довжина суфікса. | `tld_length` |
| `NoOfSubDomain` | url_derived | Кількість піддоменів. | `host_num_subdomains` |
| `HasObfuscation` | url_derived | Наявність обфускації; визначення потребує перевірки. | `url_num_encoded` |
| `NoOfObfuscatedChar` | url_derived | Кількість «обфускованих» символів; визначення потребує перевірки. | `url_num_encoded` |
| `ObfuscationRatio` | url_derived | Частка обфускованих символів; визначення потребує перевірки. |  |
| `NoOfLettersInURL` | url_derived | Кількість літер. | `url_num_letters` |
| `LetterRatioInURL` | url_derived | Частка літер. | `url_letter_ratio` |
| `NoOfDegitsInURL` | url_derived | Кількість цифр. | `url_num_digits` |
| `DegitRatioInURL` | url_derived | Частка цифр. | `url_digit_ratio` |
| `NoOfEqualsInURL` | url_derived | Кількість '='. | `url_num_equals` |
| `NoOfQMarkInURL` | url_derived | Кількість '?'. | `url_num_question` |
| `NoOfAmpersandInURL` | url_derived | Кількість '&'. | `url_num_ampersand` |
| `NoOfOtherSpecialCharsInURL` | url_derived | Інші спецсимволи; набір символів може відрізнятися від нашого. | `url_num_other_special` |
| `SpacialCharRatioInURL` | url_derived | Частка спецсимволів. | `url_special_ratio` |
| `IsHTTPS` | url_derived | Схема https. | `is_https` |
| `LineOfCode` | content | Кількість рядків HTML -> потрібне завантаження сторінки. |  |
| `LargestLineLength` | content | HTML. |  |
| `HasTitle` | content | HTML <title>. |  |
| `Title` | content | Заголовок сторінки. |  |
| `DomainTitleMatchScore` | content | Потребує заголовка сторінки. |  |
| `URLTitleMatchScore` | content | Потребує заголовка сторінки. |  |
| `HasFavicon` | content | HTML/мережа. |  |
| `Robots` | content | Вміст сторінки. |  |
| `IsResponsive` | content | Вміст сторінки. |  |
| `NoOfURLRedirect` | content | Потребує HTTP-запиту. |  |
| `NoOfSelfRedirect` | content | Потребує HTTP-запиту. |  |
| `HasDescription` | content | HTML meta. |  |
| `NoOfPopup` | content | HTML/JS. |  |
| `NoOfiFrame` | content | HTML. |  |
| `HasExternalFormSubmit` | content | HTML-форми. |  |
| `HasSocialNet` | content | Вміст сторінки. |  |
| `HasSubmitButton` | content | HTML-форми. |  |
| `HasHiddenFields` | content | HTML-форми. |  |
| `HasPasswordField` | content | HTML-форми. |  |
| `Bank` | content | Ключове слово у вмісті сторінки. |  |
| `Pay` | content | Ключове слово у вмісті сторінки. |  |
| `Crypto` | content | Ключове слово у вмісті сторінки. |  |
| `HasCopyrightInfo` | content | Вміст сторінки. |  |
| `NoOfImage` | content | HTML. |  |
| `NoOfCSS` | content | HTML. |  |
| `NoOfJS` | content | HTML. |  |
| `NoOfSelfRef` | content | HTML-посилання. |  |
| `NoOfEmptyRef` | content | HTML-посилання. |  |
| `NoOfExternalRef` | content | HTML-посилання. |  |
| `label` | target | 0 = phishing, 1 = legitimate (ІНВЕРСІЯ відносно звичної конвенції!). |  |

Підсумок: id: 1, raw_url: 1, url_derived: 20, disputed: 4, content: 29, target: 1 (усього 56)
