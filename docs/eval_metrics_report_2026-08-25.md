# Evaluation Report: S7 Ablation on SlideVQA

**Date:** 2026-08-25
**Dataset:** 167 questions, pool of 38 SlideVQA decks (760 slide pages)
**Models:** reader `gpt-5-nano` (OpenAI), verifier `qwen/qwen3.6-27b` (Groq)
**Design:** three-way ablation — Baseline, Grounded, Verified — each arm a
strict superset of the one before it, built from the same `read()` /
`ground()` / `verify()` primitives the product pipeline uses.

## Headline results

| metric | Baseline | Grounded | Verified |
|---|---|---|---|
| exact match | 60.5% | 60.5% | 60.4% |
| contains match | 77.2% | 77.2% | 77.2% |
| token F1 | 75.9% | 75.9% | 75.5% |
| grounding mean IoU | — | 0.523 | 0.523 |
| grounding hit rate | — | 75.6% | 75.6% |
| coverage | 100% | 100% | 37.6% |
| confident-wrong rate | — | — | 8.9% |

Answer accuracy (EM/F1/contains) is held constant across all three arms by
design — it is the ablation's control variable, not the quantity being
optimized. Grounding and verification are meant to move coverage and
confident-wrong rate, and they do.

## The finding that matters: the pooled numbers hide two different regimes

Splitting the Verified arm's 149 non-errored rows by whether the
reference answer is literally recoverable from the page's OCR'd text
layer (`gold_bbox` present) shows the abstention gate tracking
**citability**, not just correctness:

| subset | n | EM | coverage | wrong-of-shown |
|---|---|---|---|---|
| all | 149 | 60.4% | 37.6% | 8.9% |
| gold_bbox present | 41 | 80.5% | 97.6% | 2.5% |
| gold_bbox absent | 108 | 52.8% | 14.8% | 25.0% |

Comparing against Baseline on the identical split: Baseline's accuracy gap
(80.5% vs 52.8% EM) is **the same gap**, present even with no grounding or
verification at all. This proves the gap is a property of the question set
(extraction vs. paraphrase/aggregation questions), not a grounding failure.
What the Verified arm adds is the coverage/wrong-of-shown trade: on citable
questions it reaches near-Baseline coverage (97.6%) at a much lower error
rate (2.5% vs Baseline's 4.9%); on non-citable questions it mostly
withholds (85.2% abstain) rather than guessing, and the rare answers it
does give are wrong 25% of the time — a risk it is choosing to take rarely
rather than routinely.

**Conclusion for the write-up:** the system's binding constraint right now
is grounding *recall* — how often a citable region exists at all — not the
verifier's confidence threshold. The 37.6% pooled coverage figure should
not be read as "the verifier is overly cautious"; it should be read as "the
corpus's gold-box derivation only covers 41 of 167 questions," which is a
statement about SlideVQA and the text-recoverability of its answers, not
about the verifier's calibration.

## Fixes that make these numbers trustworthy

Two metric bugs were caught and fixed before this run:

- **`contains_match` was one-directional and not word-boundary-aware.** A
  correct terse answer scored as wrong whenever it was a substring of a
  longer reference rather than the reverse (`"grave health hazard"` vs.
  `"POSES A GRAVE HEALTH HAZARD"`). Fixed to check both directions with a
  word-boundary regex.
- **`confident_wrong_rate` used strict `exact_match`** instead of the
  project's own `contains_match`, over-counting paraphrased-but-correct
  answers as wrong. Fixed to match the same criterion the rest of the
  harness uses for correctness.

A third bug — the visual-grounding fallback pointed at the wrong Qdrant
collection — silently returned no vectors on every text-layer miss and was
only caught because a rerun after a supposed fix produced numbers
byte-identical to before the fix, which should have been impossible.

## Limitations and future work

- Grounding metrics (IoU, hit rate) are reported over only 41 of 167
  questions — the ones with a derivable gold box. State this denominator
  wherever a grounding number is quoted.
- The gap is not a `ground()` selection bug (`snap_to_box` is not the
  fix). Two honest directions: (1) an OCR-independent grounding evaluation
  that doesn't require the exact answer string to be recoverable as text,
  or (2) a benchmark with a higher fraction of text-recoverable answers
  than SlideVQA's slide-deck source material provides.

Full per-metric split table and interpretation: `docs/eval_findings_s7.md`.
Raw aggregate: `data/eval_report.json`. Raw per-question rows:
`data/eval_results_{baseline,grounded,verified}_terse.jsonl`.
