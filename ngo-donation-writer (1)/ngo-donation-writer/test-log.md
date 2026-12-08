# Test log

_Offline pipeline tests, run 08 Dec 2026 with `python tests/run_tests.py`._

## Part A - pipeline tests with a stub LLM (no network)

These test pandas analytics, validation, placeholder insertion, the safety checks and every failure path using a fake LLM that returns good and deliberately bad output. They do **not** measure how well the real Groq model writes.

| # | Test | Result | Detail |
|---|------|--------|--------|
| 1 | Wrong file (missing columns) gives a clear error | PASS | Wrong file: missing required column(s): donation_id, donor_ref, campaign, amount, donated_ |
| 2 | Completely empty file gives a clear error | PASS | The file is empty. Upload a CSV with a header row and donation records. |
| 3 | Header-only CSV gives a clear error | PASS | The CSV has the right columns but no donation rows. |
| 4 | Sample CSV has >=100 rows and both edge cases | PASS | 148 rows; missing-campaign rows=2; max amount=1,500,000 |
| 5 | pandas KPIs match an independent csv-module calculation | PASS | total=4,018,000, avg=27,148.65, repeat=62.84% |
| 6 | Totals by campaign and by month match independent calculation | PASS | 6 campaigns, 6 months |
| 7 | Indian rupee formatting | PASS | ['₹15,00,000', '₹500', '₹1,234.50', '₹1,23,45,678'] |
| 8 | Good AI output (first-time donor): exact amount + campaign inserted, no stray numbers | PASS | source=llm, amount=₹25,000, campaign=Livelihood |
| 9 | Different tone prompt for first-time vs repeat donors | PASS | system prompts differ by donor status |
| 10 | AI invents impact numbers -> rejected, safe template used, letter still exact | PASS | source=template, attempts=2, reasons=['attempt 1: body contains digits', 'attempt 1: body overstates what the NGO achieved or promises an outcome'] |
| 11 | AI overstates achievement ('has transformed') -> rejected | PASS | ['attempt 1: body overstates what the NGO achieved or promises an outcome'] |
| 12 | AI types a number word ('thousand') -> rejected | PASS | ['attempt 1: body contains a number word'] |
| 13 | Invalid AI output (not JSON) -> clear fallback, no crash | PASS | ['attempt 1: output was not valid JSON'] |
| 14 | API failure -> friendly message, template letter, no crash | PASS | AI unavailable: Groq rate limit reached. A safe template letter was used instead. |
| 15 | Missing API key -> clear message, template letter | PASS | AI unavailable: GROQ_API_KEY not found. Add it to Streamlit secrets or a .env file. A safe |
| 16 | EDGE: missing campaign - AI that names a campaign is rejected; letter names none | PASS | source=template; notes=['No campaign recorded - the letter thanks the donor in general terms.'] |
| 17 | EDGE: missing campaign - good AI output accepted | PASS | source=llm |
| 18 | EDGE: very large corporate donation - exact amount, flagged for human review | PASS | amount=₹15,00,000, needs_review=True |
| 19 | Privacy: only masked ID, type, status, campaign are sent - never amount or CSV | PASS | keys=['campaign', 'campaign_context', 'donor_ref', 'donor_status', 'donor_type'] |
| 20 | Board summary: AI using only supplied figures is accepted | PASS | source=llm |
| 21 | Board summary: AI inventing a figure is rejected -> template with only pandas figures | PASS | source=template; reasons=['attempt 1: contains figures not supplied by pandas: 99'] |
| 22 | No API key committed anywhere in the repo | PASS | no key-like strings found |

**Result: 22/22 passed.**

## Part B - live Groq tests and prompt improvement

_Not run yet._ Run these with your own key, then paste the results here:

```
python tests/run_tests.py --live --prompt v1   # baseline
python tests/run_tests.py --live --prompt v2   # the ONE prompt change
```

Then write 2-3 honest sentences: did v2 help (compare the 'first-attempt pass' rates), stay the same, or get worse?
