# Budget gate (Part B), 28 Nov 2026

Planning estimate only. The numbers reported in the paper must come from the real pipeline logs.

## Setup
- 20 HotpotQA **train** questions (`random.Random(0).sample`, held-out IDs excluded). This is not the held-out slice and not Dev.
- Prompt shapes: S0 (question only), RAG k=5, RAG k=10, and the S2-MI round-1 JSON call (found / missing / query), all at temperature 0.
- S2 is estimated as the round-1 JSON call plus one 2k-paragraph answer call (the same length as S1-2k).
- **Provenance / AI use:** these measurements were run by Claude Code with a throwaway script. That script is not part of the submitted pipeline and is not in this repo. Mention this in the AI-use statement.

## Files
- `budget_bm25_raw.json`: **main run.** Paragraphs come from the real `retrieve()` (BM25 over the 509,300-paragraph pool). Contains per-call tokens, seconds, replies and gold-title overlap.
- `budget_proxy_raw.json`: first run. Paragraphs came from each question's own HotpotQA context (a length proxy only). Replies are truncated to 200 characters.
- `summary_bm25.txt`: summary printed from `budget_bm25_raw.json`.

## Key numbers (main run, mistral-small-2603)
| System | tokens / question | full Dev (7,405 q) |
|---|---|---|
| S0 | 72 | $0.09 |
| S1 | 591 | $0.67 |
| S1-2k | 1,113 | $1.25 |
| S2-plain | 1,820 | $2.41 |
| S2-MI | 1,820 | $2.41 |
| **Total** | 51,835 calls, 40.1M tokens | **$6.84** |

- One held-out configuration (500 q, all 5 systems): about $0.46.
- Rate limits from the API response headers: **100 requests/min, 100,000 tokens/min**. So all 5 systems on full Dev need at least about 8.6 h of calls (about 11.8 h one at a time).
- The 20 JSON-mode round-1 replies all parsed with found / missing / query.
- Prices assumed: $0.15 in / $0.60 out per 1M tokens (Small), $0.15 / $0.15 (Ministral 8B). **These still need to be confirmed on Mistral's official pricing page.**
- Model IDs checked against the API: `mistral-small-2603` and `ministral-8b-2512` are valid. `mistral-small-4-0-26-03` returns 404.
