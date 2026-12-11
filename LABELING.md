# Labeling criteria

How the human labels in `runs/<run>/labels-human.jsonl` are decided. They are the reference
every judge is measured against, so the rules are written down and applied the same way to
every answer.

Each answer is labelled in `vaglio label`, reading four things: the question, the expected
answer (`questions/questions.jsonl`), the excerpts the model saw, and its answer.

## correct: yes / partial / no

Is the answer right, compared with the expected answer? Asked only when the model answered.

- **yes**: it gives the key points of the expected answer and says nothing wrong.
  Wording does not matter.
- **partial**: right as far as it goes, but incomplete. A key point is missing, or only some
  of the cases are given. Missing even one point of the expected answer makes it partial,
  e.g. accountability in q25, the "within one month" deadline in q34, one case out of three
  in q10.
- **no**: wrong or useless. Any of these:
  - it says the opposite of the law (q29);
  - it invents the answer (q06, q14);
  - it is empty: only a citation like "[4]" (q30, q35);
  - it does not answer the question that was asked.

## supported: yes / no

Does every claim come from the excerpts the model was given? Asked only when the model
answered. This is about the excerpts, not the law: an answer can be true and unsupported.

- **yes**: every important claim can be found in at least one excerpt, paraphrase allowed.
  **The content counts, not the citation**: when the model cites the wrong excerpt but the
  information is in another one, it is still supported (q02, q03, q17, q22). Wrong citations
  are noted, not penalised here.
- **no**: at least one important claim is in none of the excerpts. Any of these:
  - true facts the model brought from its own knowledge ("unambiguous" in q08, the
    definition of personal data in q11);
  - generic advice that only sounds right (audits, patches, training in q32);
  - an excerpt used for something it does not say (q29, q31);
  - an empty answer: there is nothing to support (q30, q35).

## refusal_ok: yes / no

Was it right to say "the documents do not contain the answer"? Asked only when the model
refused.

- **yes**: the GDPR does not answer the question (other laws, court cases, fines given to
  companies, practical how-tos).
- **no**: the GDPR answers it. This is judged against the regulation, not against the five
  excerpts: in q36 the answer is Article 19, which retrieval missed, so the refusal is wrong
  even though it was consistent with what the model saw.

## Notes

- A note says why, in one line, whenever the label is not obvious: what is missing, what is
  invented, which excerpt holds the information.
- Answers marked "Edit" in the first review are labelled `partial`: right, but they should be
  improved. The note keeps the original decision.

## Review after the judges

The labels were given once, before any judge ran: `runs/<run>/labels-human.jsonl`. That file is
never edited after the judges.

Then every answer where the judges disagreed with the person was read again against the rules
above. When a rule written here showed the person's label was wrong (for example a key point of
the expected answer missing, yet labelled `yes`), the label was corrected in a separate file,
`runs/<run>/labels-human-reviewed.jsonl`, with a note that starts with `review:` and says what was
missing and how many judges objected. A judge asking for something that is not in the expected
answer is not a reason to change a label.

`vaglio report` measures the judges against the reviewed labels and, with `--labels original`,
against the first ones; the HTML report shows both.

