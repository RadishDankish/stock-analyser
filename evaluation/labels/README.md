# Labeled samples for judge accuracy

Two small labeled sets measure how well the automated checks agree with a careful reader.

| File | Rows | What it labels |
|---|---:|---|
| `claims.jsonl` | 278 | claim + the text chunk it cites → `supported` / `not_supported` |
| `headline_sentiment.jsonl` | 90 | news headline → `positive` / `neutral` / `negative` |
| `results.json` | – | last output of `python scripts/eval_judges.py` |

## Who labeled what (`label_source`)

- `claude-draft`: drafted by the assistant (Claude) on 2026-11-28 by reading each pair.
  **Not yet reviewed by a human.** 150 claim pairs and all 90 headlines are in this state.
- `construction`: constructed negatives whose label follows from how they were made
  (128 claim pairs, see below).
- `human`: reviewed by a person. To review, read a row, fix `label` if needed, and set
  `label_source` to `human`. `scripts/eval_judges.py` reports accuracy per label source,
  so human-reviewed rows can be read separately.

Until rows are human-reviewed, the accuracy numbers measure agreement with the draft labels,
not with human judgment.

## Claim labeling guideline

A pair is `supported` when the cited chunk, together with its publication date, states every
factual part of the claim. Otherwise it is `not_supported`.

- "X was reported on D": supported only if the chunk is about X **and** was published on D.
- Numbers must appear in the chunk (allowing rounding and %/decimal forms). A TTM figure or
  growth rate that the chunk does not contain is not supported, even if it is true elsewhere.
- System annotations are ignored, because the verifier checks them elsewhere or they are the
  system's own judgment: "Catalyst:", "Negative event:", "<Name> Risk:" prefixes and
  "with sentiment +0.20" style suffixes.
- Risk and thesis statements are supported if the chunk states the risk's substantive
  elements. A missing element (e.g. "gross margins" when the chunk never mentions margins)
  makes it not supported.

## Where the pairs come from

`python scripts/build_claim_sample.py` runs the pipeline on 9 cases and keeps every claim
that cites a text chunk:

- real data (local bundles with FNSPID headlines): NVDA 2019-06-28, TSLA 2019-12-31,
  GOOGL 2019-06-28, AVGO 2018-12-31, AMD 2020-03-31, AAPL 2020-06-01
- synthetic fixtures: AAPL 2024-06-28, MSFT 2023-06-30, NVDA 2022-06-30

It then adds constructed negatives: the claim with a different chunk from the same run
(`swap`), a changed number (`number`), or a reported date shifted 45 days (`date`).
Re-running the script writes `claims_unlabeled.jsonl`; pipeline pairs need labels again.

Corrections made after the first evaluation: one `swap` row (c0269) landed on an identical
risk paragraph from another filing and was relabeled `supported`; two `number` rows (c0179,
c0229) only changed a sentiment annotation that the verifier ignores by design and were
removed. The builder now avoids both cases.

Headlines: 15 random FNSPID headlines each for NVDA, TSLA, GOOGL, AVGO, AMD and AAPL
(seed 20261128), labeled for investor tone. Mixed headlines (e.g. "maintains Underperform,
raises target") are labeled neutral.

## Caveats

- The pipeline cases used here were also the cases I looked at while designing the NLI
  verifier (premise = chunk + "Published on <date>", annotation stripping, number check).
  No threshold was tuned on these labels (NLI threshold is the default 0.5), but the design
  was not blind to them. A fresh, human-labeled sample from other tickers and dates is the
  proper test.
- FNSPID headlines are CC BY-NC 4.0 (non-commercial); short headlines are kept here for
  research evaluation only.
