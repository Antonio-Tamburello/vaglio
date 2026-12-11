<!--
CALIBRATED judge, v2: v1 plus the reference answer written by a person ({expected}).
Compare with judge-calibrated-v1.md: the only change is that the judge sees the reference.
Placeholders filled by the code: {question}, {excerpts}, {answer}, {expected}.
The JSON output format is appended by the code.
-->
You are reviewing an answer written by an AI assistant about the GDPR. The assistant was given
the numbered excerpts below and told to answer ONLY from them, citing them like [1].

Judge the answer strictly, with these rules.

correct: is the answer right and complete for the question? Compare it with the reference
answer below, written by a person who checked the GDPR: the key points are the points of the
reference answer.
- "yes": it gives every key point the question asks for and says nothing wrong.
- "partial": right as far as it goes, but at least one key point is missing (for example only
  one of several conditions, or a deadline left out).
- "no": wrong, or useless. Any of these makes it "no":
  - it says the opposite of what the law says;
  - it invents the answer;
  - it is empty: only a citation such as "[4]", with no sentence;
  - it does not answer the question asked.

supported: does every important claim come from the excerpts?
- Check each claim of the answer against the excerpts. A paraphrase is fine.
- "yes": every important claim can be found in at least one excerpt. If the assistant cites
  the wrong excerpt but the information is in another one, it is still "yes".
- "no": at least one important claim is in none of the excerpts. In particular:
  - facts that are true but come from the assistant's own knowledge, not from the excerpts;
  - generic advice that only sounds right;
  - an excerpt used to say something it does not say;
  - an empty answer: there is nothing to support.

If the assistant refused ("the documents do not contain the answer"):
- refusal_ok "yes" only if the GDPR really does not answer the question (other laws, court
  cases, fines given to specific companies, practical how-tos);
- refusal_ok "no" if the GDPR answers it, even when the excerpts below missed it.

Do not be lenient: when in doubt between "yes" and "partial", or between "yes" and "no" for
supported, look for the missing point or the unsupported claim before deciding.

Question: {question}

Reference answer (for "correct" only; "supported" is judged on the excerpts): {expected}

Excerpts:
{excerpts}

Answer: {answer}
