Subject: Update — evaluation results and the three implementation changes

Dear Sir,

Here is a summary of the evaluation work and the code changes since your
last review.

## 1. Evaluation (S7 eval harness)

The eval harness is built and has produced its first full run: 167
questions from a pool of 38 SlideVQA decks (760 slide pages), three-way
ablation (Baseline / Grounded / Verified), each arm built from the same
`read()` / `ground()` / `verify()` pieces the product pipeline uses, not a
stage-skip switch. Reader is `gpt-5-nano` (OpenAI), verifier is
`qwen/qwen3.6-27b` (Groq) — deliberately different models per the
self-preference-bias argument in the proposal.

**Headline numbers (verified arm, 149 non-errored rows):**

| metric | value |
|---|---|
| exact match | 60.4% |
| contains match | 77.2% |
| token F1 | 75.5% |
| grounding mean IoU | 0.523 |
| grounding hit rate | 75.6% |
| coverage (fraction answered) | 37.6% |
| confident-wrong rate | 8.9% |

Answer accuracy (EM/F1) is unchanged from the ungrounded baseline by
design — it is the control variable. Grounding and verification are not
meant to move it; they are meant to move coverage and confident-wrong rate,
which is where the actual research question lives.

**Key finding this week — the pooled numbers above conflate two different
things.** Splitting the 149 rows by whether the reference answer is
recoverable from the page's text layer (`gold_bbox` present, 41 of 149
rows) versus not (108 of 149), and comparing against the Baseline arm on
the same split:

- Where the answer is citable: Verified reaches 97.6% coverage at a 2.5%
  wrong-of-shown rate, against Baseline's 4.9% wrong on the same 41
  questions at 100% coverage.
- Where the answer is not citable: Verified drops to 14.8% coverage, and
  the few it does answer are wrong 25.0% of the time.

Three things follow from this, in order of importance:

1. **The layer does not hurt accuracy.** Verified's EM/F1 match Baseline's
   exactly on both subsets (0.805/0.902 vs 0.528/0.699 EM/F1) — the gate
   withholds answers, it does not change them. This is the ablation's
   control-variable design holding as designed.
2. Where evidence is citable, the system is close to a usable operating
   point: high coverage, low wrong-of-shown.
3. **The pooled 37.6% coverage is a statement about the corpus and the
   gold-box derivation, not about the verifier's threshold.** The accuracy
   gap between citable and non-citable questions (0.805 vs 0.528 EM)
   exists identically in the ungrounded Baseline arm, so it reflects
   question difficulty (extraction vs paraphrase/aggregation), not
   grounding failure. The binding constraint going forward is grounding
   RECALL on questions whose answer isn't literally on the page, not the
   verifier's confidence threshold. Full write-up with both split tables
   is in `docs/eval_findings_s7.md`.

**Fixes made to the eval harness itself this cycle**, since a wrong metric
implementation would have made every number above meaningless:
- `contains_match` was one-directional and not word-boundary aware, so a
  correct terse answer against a longer reference (e.g. "grave health
  hazard" against "POSES A GRAVE HEALTH HAZARD") scored as wrong.
- `confident_wrong_rate` was using strict `exact_match` instead of the
  project's own `contains_match`, over-counting paraphrased-but-correct
  answers as wrong.
- The visual-grounding fallback inside `cmd_eval_run` was pointed at the
  wrong Qdrant collection, so it silently returned no vectors on every
  text-layer miss — caught only because a rerun produced byte-identical
  numbers to the pre-fallback run, which should not have been possible.

## 2. Code changes — your three recommendations

**(1) PLAID pooled prefetch wired into the query path.** `search()` now
issues a coarse prefetch against the mean-pooled row vectors (stored since
S3 but never queried) ahead of the exact MaxSim rerank, matching PLAID's
compress-then-rerank design rather than scoring every page at full
resolution. Query vectors are not pooled — only stored page vectors are —
since a query has no 2D patch grid to pool over.

**(2) Multi-claim verification runs concurrently.** Each claim in an
answer used to wait for the previous claim's Groq round trip to finish
before starting its own. Verification for all claims in an answer now runs
concurrently (bounded at 3 in flight), cutting the multi-claim latency from
N sequential round trips to roughly one. This required making the Groq
key-rotation logic thread-safe — the existing rotation state was written
for one caller at a time, and a race there would have attached a rate-limit
cooldown to the wrong key under concurrent load.

**(3) OCR fallback for scanned pages at ingest.** A PDF page with no
embedded text layer (scanned rather than born-digital) previously caused
the whole document to be rejected. It now falls back to Tesseract OCR for
that page's word boxes, while every born-digital page is completely
unaffected — the fallback only fires when the text layer is genuinely
empty. Verified working end-to-end against the real tesseract binary, not
just a mocked test.

All three are merged to `master`, full test suite green (704 passed, 16
skipped) on each.

Happy to walk through any of this in more detail.

Regards,
Kushal
