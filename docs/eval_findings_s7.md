# S7 eval findings: gold_bbox-conditioned metrics

Manual note kept for report writing. Measured 2026-08-25 on the `verified` arm,
149 non-errored rows of a 167-question run (18 verifier errors dropped), manifest
`data/slidevqa_manifest.jsonl`, pool of 38 SlideVQA decks and 760 slide pages.
Models: reader `gpt-5-nano` (OpenAI), verifier `qwen/qwen3.6-27b` (Groq).
Source data: `data/eval_results_{baseline,grounded,verified}_terse.jsonl`,
aggregate in `data/eval_report.json`.

## The split

`gold_bbox` exists only when the reference answer string appears literally in
that page's OCR'd text layer (S7 design, Section 3: gold regions are derived,
never annotated). 41 of the 149 verified rows have one; 108 do not. The two
halves behave nothing alike, and reporting only the pooled number hides it.

| Subset | n | EM | contains | token F1 | coverage | abstained | wrong of shown |
|---|---|---|---|---|---|---|---|
| All verified rows | 149 | 0.604 | 0.772 | 0.755 | 0.376 | 93 | 5 / 56 = 8.9% |
| `gold_bbox` present | 41 | 0.805 | 0.951 | 0.902 | 0.976 | 1 | 1 / 40 = 2.5% |
| `gold_bbox` absent | 108 | 0.528 | 0.704 | 0.699 | 0.148 | 92 | 4 / 16 = 25.0% |

Baseline arm on the same two subsets, for the accuracy comparison (baseline
answers everything, so coverage is 1.0 by construction):

| Subset | n | EM | contains | token F1 | wrong of shown |
|---|---|---|---|---|---|
| `gold_bbox` present | 41 | 0.805 | 0.951 | 0.902 | 2 / 41 = 4.9% |
| `gold_bbox` absent | 126 | 0.540 | 0.714 | 0.712 | 36 / 126 = 28.6% |

## Interpretation

Two different quantities are being conflated by the pooled numbers.

**Comprehension** (EM, contains, F1) is a property of the reader and does not
depend on the abstention gate: the verified arm's accuracy on each subset is
identical to the baseline arm's on the same subset (0.805 / 0.902 and
0.528-0.540 / 0.699-0.712). The gate withholds answers, it does not change
them, which is exactly what the ablation's control-variable design predicts.

**Citation-gated behaviour** (coverage, wrong-of-shown) is dominated by
whether a citable region could be found at all, not by the verifier's score
threshold. Where a region exists, the system answers 97.6% of the time and is
wrong on 2.5% of what it shows. Where no region exists, it answers 14.8% of the
time. The `abstained = score < threshold or not regions` rule in
`agent/core.py` means "no region" forces abstention structurally, and on this
corpus that branch, not the threshold, is what produced 92 of the 93
abstentions.

The accuracy gap between the subsets (0.805 vs 0.528 EM) is a property of the
QUESTIONS, not of the system: a question whose reference answer appears
verbatim on the slide is an extraction question, and one whose answer does not
is a paraphrase, aggregation, or numeric-reasoning question. Both the baseline
and the verified arm show the same gap, so it cannot be attributed to
grounding.

## For the report

Frame it as three statements, in this order.

1. The layer does not degrade accuracy. Verified matches Baseline on both
   subsets, which is the ablation's control condition holding.
2. Where the evidence is citable, the system is close to a usable operating
   point: 97.6% coverage at a 2.5% wrong-of-shown rate, against the baseline's
   4.9% at 100% coverage on the same 41 questions.
3. The pooled 37.6% coverage is a statement about the corpus and the gold-box
   derivation, not about the verifier. The binding constraint is grounding
   RECALL on questions whose answer is not literally on the page.

## Future work flag

The fix is NOT a `snap_to_box` change. Two honest directions:

- **OCR-independent grounding**, so a claim can be cited to a region even when
  the answer string was never recovered as text. This is the visual path doing
  real work rather than backstopping the text path.
- **A more text-recoverable benchmark**, or a born-digital corpus, so the
  gold-box derivation covers more of the question set and the grounding metric
  is reported over more than 41 of 167 questions.

State the 41-of-167 denominator anywhere a grounding number appears.
