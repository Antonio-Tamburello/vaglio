# Vaglio

**How far can you trust your LLM judge?**

LLM judges grade the answers of RAG systems everywhere, usually without anyone checking how
often they are wrong. Vaglio is my approach to evaluating a RAG and, above all, the LLM judge
that grades it: before trusting a judge, measure it against a person, on answers it was never
tuned on, and let the two check each other.

Here it is applied to a small RAG over the GDPR: it answers 40 questions, a person labels every
answer, and 15 LLM judges (5 models × 3 prompts) label the same answers. The method does not
depend on the GDPR: it works for any RAG, chatbot or LLM feature whose answers can be checked.

> _Vaglio_ is Italian for "sieve": to pass something through the _vaglio_ means to examine it
> carefully and keep only what holds up.

![Bad answers caught by each judge](reports/judges.svg)

## Results

On the 20 test questions (5 bad answers, 5 perfect ones, labels reviewed as described below):

- **A naive local judge catches none of the bad answers.** qwen2.5vl 7B and gemma3 12B approve
  almost everything, whatever the prompt: 0–1 of 5, kappa ≈ 0.
- **Written criteria fix it, on a capable model.** With the criteria of
  [LABELING.md](LABELING.md) in the prompt (`calibrated-v1`), every Claude model catches 5 of 5.
- **The smallest model is enough.** Claude Haiku with `calibrated-v1` catches 5 of 5 with no
  false alarms, like Claude Opus, at **97% lower cost**, and needs no reference answer, so it
  works where there is none: in production.

| Judge (test questions) | Bad answers caught | False alarms | κ correct | κ supported | Cost vs most expensive |
| --- | --- | --- | --- | --- | --- |
| naive · qwen2.5vl 7B (local) | 0/5 | 0/5 | 0.00 | 0.00 | free |
| calibrated-v2 · gemma3 12B (local) | 1/5 | 0/5 | 0.12 | 0.00 | free |
| naive · Claude Haiku 5.5 | 4/5 | 0/5 | 0.39 | 0.81 | -98% |
| **★ calibrated-v1 · Claude Haiku 5.5** | **5/5** | **0/5** | 0.83 | 1.00 | **-97%** |
| calibrated-v1 · Claude Opus 5.5 | 5/5 | 0/5 | 1.00 | 0.84 | most expensive |

All 15 judges, answer by answer: [`reports/index.html`](reports/index.html), or
`uv run vaglio report`.

**Bad answers caught**: answers the person marked wrong, unsupported or wrongly refused that the
judge did not approve. **False alarms**: answers the person found perfect that the judge
rejected. **κ (Cohen's kappa)**: agreement with the person beyond chance; a judge that approves
everything can agree 70% of the time and still score 0. Judges are ranked by bad answers caught,
then false alarms, then cost.

## The judges checked the person too

The labels were given once, before any judge ran. Then every disagreement was read again: in 6
answers the Claude judges were right, the person had approved answers that missed a key point
of the expected answer, against the person's own written rule. Those 6 labels were corrected in
a separate file; the first ones are kept.

| | False alarms of the calibrated Claude judges |
| --- | --- |
| Against the first labels ([`labels-human.jsonl`](runs/baseline-qwen25vl/labels-human.jsonl)) | 3–5 of 9 |
| Against the reviewed labels ([`labels-human-reviewed.jsonl`](runs/baseline-qwen25vl/labels-human-reviewed.jsonl)) | 0–1 of 5 |

Each correction says what was missing and how many judges objected. A judge asking for
something outside the expected answer was not a reason to change a label.

## How it works

1. **Questions**: [`questions/questions.jsonl`](questions/questions.jsonl), 40 questions with
   expected answers and the articles that hold them; 20 `dev` (to write the judges), 20 `test`.
2. **Answers**: a RAG (hybrid BM25 + embeddings, qwen2.5vl 7B) answers them; the answers are
   frozen in [`runs/`](runs/baseline-qwen25vl/), so every label refers to the exact same text.
3. **Labels**: a person labels each answer `correct` (yes / partial / no), `supported` (every
   claim is in the excerpts) or `refusal_ok`, following [LABELING.md](LABELING.md).
4. **Judges**: each is a model plus a prompt file in [`prompts/`](prompts/): `naive-v1` (the
   prompt anyone would write first), `calibrated-v1` (the labelling criteria), `calibrated-v2`
   (+ the reference answer). Judges never see the human labels.
5. **Report**: `vaglio report` compares every judge with the person.

## Limits

- Small numbers: 5 bad answers among the test questions. The gap between 0 and 5 is clear; a
  gap of one answer is not.
- The criteria were written after reading the labels, and the review was done after seeing the
  judges: both are declared, and the first labels are kept.
- Only small local models (7B, 12B) were tried.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) for local models,
an Anthropic API key for Claude (see `.env.example`).

```sh
uv sync --extra anthropic
uv run vaglio judge -j calibrated --prompt v1 -m anthropic:claude-haiku-5-5 -s all
uv run vaglio report --split test        # add --html to rebuild reports/
```

Costs are computed from the tokens each judge used and your own `pricing.json` (see
`pricing.example.json`); only relative costs are shown.

## Apply it to your own case

1. Write 30–50 questions with the expected answer and where it comes from; split them into
   `dev` and `test`.
2. Let your system answer them once and freeze the answers.
3. Label every answer yourself, following criteria you write down first.
4. Write the judge prompt on the `dev` questions only; compare judges and models on `test`.
5. Read every disagreement: fix the judge when it is wrong, and your labels when you are.
6. Pick the cheapest judge that catches the bad answers without false alarms.

## Takeaway

LLM judges do not replace the person, but they can work alongside: when they disagree, the
judge is often wrong and sometimes the person is. Before you trust a judge, measure how many bad
answers it lets through. Here a naive local judge let through all of them; a small model with written
criteria let through none, at 3% of the cost of the largest one.

## License

Code: [Apache-2.0](LICENSE). Corpus: © European Union, reuse authorised with acknowledgement of
the source; see [corpus/README.md](corpus/README.md). Built with Claude Code inside explicit
guardrails ([CLAUDE.md](CLAUDE.md)); design, labelling and review are human.
