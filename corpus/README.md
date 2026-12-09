# Corpus

| File | What it is |
| --- | --- |
| `gdpr-en.jsonl` | Regulation (EU) 2016/679 (GDPR), English, one chunk per line |
| `gdpr-it.jsonl` | The same regulation, Italian |

Every official language version of an EU regulation is equally authentic, so the two files say
the same thing: the same questions can be asked in both languages.

**Source:** © European Union, [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj),
retrieved from the Publications Office of the European Union. Reuse is authorised provided the
source is acknowledged ([Commission Decision 2011/833/EU](https://eur-lex.europa.eu/eli/dec/2011/833/oj)).
Only the Official Journal versions are authentic; these files are a derived, plain-text copy
split for retrieval.

**Rebuild:** `uv run vaglio ingest` downloads the official XHTML into `data/raw/` and writes
these files again. Each line is a chunk:

```json
{"id": "en:art17:0", "lang": "en", "kind": "article", "number": 17,
 "title": "Right to erasure ('right to be forgotten')", "paragraphs": [1], "text": "1. The data subject ..."}
```
