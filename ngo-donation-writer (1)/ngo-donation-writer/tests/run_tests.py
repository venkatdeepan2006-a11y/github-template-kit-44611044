"""Test runner.

  python tests/run_tests.py                 offline tests (stub LLM, no network) -> writes test-log.md
  python tests/run_tests.py --live          live Groq letters (needs GROQ_API_KEY) -> writes test-log-live-<ver>.md
  python tests/run_tests.py --live --prompt v1   (then again with v2) to compare prompt versions honestly
"""
import argparse
import csv
import datetime
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core  # noqa: E402

SAMPLE = ROOT / "data" / "donations.csv"
df, _ = core.load_and_validate(SAMPLE)
KNOWN = sorted(df["campaign"].dropna().unique().tolist())

first_row = df[(df.first_time == "Yes") & df.campaign.notna() & (df.donor_type == "Individual")].iloc[0]
repeat_row = df[(df.first_time == "No") & df.campaign.notna() & (df.donor_type == "Individual")].iloc[0]
corp_row = df[(df.donor_type == "Corporate") & (df.amount < core.LARGE_DONATION_THRESHOLD)].iloc[0]
large_row = df[df.amount >= core.LARGE_DONATION_THRESHOLD].iloc[0]
nocamp_row = df[df.campaign.isna()].iloc[0]

GOOD = {"subject": "Thank you for your support",
        "paragraphs": ["Thank you for your generous gift of {{AMOUNT}} to our {{CAMPAIGN}} campaign.",
                       "This campaign supports children's access to learning. We are truly grateful."]}
GOOD_NOCAMP = {"subject": "Thank you for your support",
               "paragraphs": ["Thank you for your generous gift of {{AMOUNT}}.",
                              "Your support helps our work and the communities we serve."]}


def stub(response, capture=None):
    def f(system, user):
        if capture is not None:
            capture.append((system, user))
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)
    return f


def numbers_outside_placeholders_ok(text_with_values, row):
    """After substitution, the only digits allowed are those of the amount and the date."""
    amount = core.format_inr(row["amount"])
    date = f"{row['donated_on'].day} {row['donated_on']:%B %Y}"
    t = text_with_values.replace(amount, "").replace(date, "")
    return not re.search(r"\d", t)


TESTS = []


def test(name):
    def deco(fn):
        TESTS.append((name, fn))
        return fn
    return deco


@test("Wrong file (missing columns) gives a clear error")
def _():
    try:
        core.load_and_validate(io.StringIO("a,b\n1,2\n"))
    except core.DataError as e:
        return "Missing" in str(e) or "missing" in str(e), str(e)[:90]
    return False, "no error raised"


@test("Completely empty file gives a clear error")
def _():
    try:
        core.load_and_validate(io.StringIO(""))
    except core.DataError as e:
        return "empty" in str(e).lower(), str(e)[:90]
    return False, "no error raised"


@test("Header-only CSV gives a clear error")
def _():
    try:
        core.load_and_validate(io.StringIO(",".join(core.REQUIRED_COLUMNS) + "\n"))
    except core.DataError as e:
        return "no donation rows" in str(e), str(e)[:90]
    return False, "no error raised"


@test("Sample CSV has >=100 rows and both edge cases")
def _():
    ok = len(df) >= 100 and df.campaign.isna().any() and (df.amount >= core.LARGE_DONATION_THRESHOLD).any()
    return ok, f"{len(df)} rows; missing-campaign rows={int(df.campaign.isna().sum())}; max amount={df.amount.max():,.0f}"


@test("pandas KPIs match an independent csv-module calculation")
def _():
    with open(SAMPLE, newline="") as f:
        rows = list(csv.DictReader(f))
    amts = [float(r["amount"]) for r in rows]
    rep = sum(r["first_time"] == "No" for r in rows) / len(rows) * 100
    k = core.kpis(df)
    ok = abs(k["total"] - sum(amts)) < 1e-6 and abs(k["average"] - sum(amts) / len(amts)) < 1e-6 \
        and abs(k["repeat_rate"] - rep) < 1e-9
    return ok, f"total={k['total']:,.0f}, avg={k['average']:,.2f}, repeat={k['repeat_rate']:.2f}%"


@test("Totals by campaign and by month match independent calculation")
def _():
    with open(SAMPLE, newline="") as f:
        rows = list(csv.DictReader(f))
    c, m = {}, {}
    for r in rows:
        c[r["campaign"] or core.UNSPECIFIED] = c.get(r["campaign"] or core.UNSPECIFIED, 0) + float(r["amount"])
        m[r["donated_on"][:7]] = m.get(r["donated_on"][:7], 0) + float(r["amount"])
    bc = core.totals_by_campaign(df).set_index("campaign_label")["total"].to_dict()
    bm = core.totals_by_month(df).set_index("month")["total"].to_dict()
    return bc == c and bm == m, f"{len(c)} campaigns, {len(m)} months"


@test("Indian rupee formatting")
def _():
    got = [core.format_inr(1500000), core.format_inr(500), core.format_inr(1234.5), core.format_inr(12345678)]
    return got == ["₹15,00,000", "₹500", "₹1,234.50", "₹1,23,45,678"], str(got)


@test("Good AI output (first-time donor): exact amount + campaign inserted, no stray numbers")
def _():
    res = core.generate_letter(first_row, stub(GOOD), KNOWN)
    text = res.subject + res.body
    ok = (res.source == "llm" and core.format_inr(first_row["amount"]) in text
          and first_row["campaign"] in text and numbers_outside_placeholders_ok(text, first_row))
    return ok, f"source={res.source}, amount={core.format_inr(first_row['amount'])}, campaign={first_row['campaign']}"


@test("Different tone prompt for first-time vs repeat donors")
def _():
    cap1, cap2 = [], []
    core.generate_letter(first_row, stub(GOOD, cap1), KNOWN)
    core.generate_letter(repeat_row, stub(GOOD, cap2), KNOWN)
    return ("FIRST gift" in cap1[0][0] and "has given before" in cap2[0][0]
            and cap1[0][0] != cap2[0][0]), "system prompts differ by donor status"


@test("AI invents impact numbers -> rejected, safe template used, letter still exact")
def _():
    bad = {"subject": "Thank you", "paragraphs": ["Your {{AMOUNT}} to {{CAMPAIGN}} helped 500 children and will transform lives."]}
    res = core.generate_letter(first_row, stub(bad), KNOWN)
    text = res.subject + res.body
    ok = res.source == "template" and res.attempts == 2 and numbers_outside_placeholders_ok(text, first_row) \
        and core.format_inr(first_row["amount"]) in text
    return ok, f"source={res.source}, attempts={res.attempts}, reasons={res.llm_issues[:2]}"


@test("AI overstates achievement ('has transformed') -> rejected")
def _():
    bad = {"subject": "Thank you", "paragraphs": ["Your {{AMOUNT}} gift to {{CAMPAIGN}} has transformed our village."]}
    res = core.generate_letter(repeat_row, stub(bad), KNOWN)
    return res.source == "template" and any("overstates" in i for i in res.llm_issues), str(res.llm_issues[:1])


@test("AI types a number word ('thousand') -> rejected")
def _():
    bad = {"subject": "Thank you", "paragraphs": ["Thank you for {{AMOUNT}} to {{CAMPAIGN}}; thousand thanks."]}
    res = core.generate_letter(first_row, stub(bad), KNOWN)
    return res.source == "template" and any("number word" in i for i in res.llm_issues), str(res.llm_issues[:1])


@test("Invalid AI output (not JSON) -> clear fallback, no crash")
def _():
    res = core.generate_letter(first_row, stub("Sure! Here is your letter: Dear donor..."), KNOWN)
    return res.source == "template" and any("not valid JSON" in i for i in res.llm_issues), str(res.llm_issues[:1])


@test("API failure -> friendly message, template letter, no crash")
def _():
    res = core.generate_letter(first_row, stub(core.LLMError("Groq rate limit reached.")), KNOWN)
    return res.source == "template" and res.attempts == 1 and any("AI unavailable" in n for n in res.notes), res.notes[0][:90]


@test("Missing API key -> clear message, template letter")
def _():
    def no_key(system, user):
        raise core.LLMError("GROQ_API_KEY not found. Add it to Streamlit secrets or a .env file.")
    res = core.generate_letter(first_row, no_key, KNOWN)
    return res.source == "template" and "GROQ_API_KEY" in " ".join(res.notes), res.notes[0][:90]


@test("EDGE: missing campaign - AI that names a campaign is rejected; letter names none")
def _():
    sneaky = {"subject": "Thank you", "paragraphs": ["Thank you for {{AMOUNT}} towards our Education work."]}
    res = core.generate_letter(nocamp_row, stub(sneaky), KNOWN)
    text = res.subject + res.body
    ok = res.source == "template" and not any(c.lower() in text.lower() for c in KNOWN) \
        and core.format_inr(nocamp_row["amount"]) in text
    return ok, f"source={res.source}; notes={res.notes[:1]}"


@test("EDGE: missing campaign - good AI output accepted")
def _():
    res = core.generate_letter(nocamp_row, stub(GOOD_NOCAMP), KNOWN)
    return res.source == "llm" and core.format_inr(nocamp_row["amount"]) in res.body, f"source={res.source}"


@test("EDGE: very large corporate donation - exact amount, flagged for human review")
def _():
    res = core.generate_letter(large_row, stub(GOOD), KNOWN)
    amt = core.format_inr(large_row["amount"])
    return res.needs_review and amt in res.body and numbers_outside_placeholders_ok(res.subject + res.body, large_row), \
        f"amount={amt}, needs_review={res.needs_review}"


@test("Privacy: only masked ID, type, status, campaign are sent - never amount or CSV")
def _():
    cap = []
    core.generate_letter(first_row, stub(GOOD, cap), KNOWN)
    payload = json.loads(cap[0][1])
    allowed = {"donor_ref", "donor_type", "donor_status", "campaign", "campaign_context"}
    amount_str = str(int(first_row["amount"]))
    ok = set(payload) <= allowed and re.fullmatch(r"D-\d{3}", payload["donor_ref"]) and amount_str not in cap[0][1]
    return bool(ok), f"keys={sorted(payload)}"


def _facts():
    month = sorted(df["month"].unique())[-1]
    return core.month_facts(df, month)[1]


@test("Board summary: AI using only supplied figures is accepted")
def _():
    f = _facts()
    good = {"title": f"Fundraising in {f['month_label']}",
            "paragraphs": [f"We raised {f['total_raised']} from {f['number_of_gifts']} gifts.",
                           f"The top campaign was {f['top_campaign']} with {f['top_campaign_total']}.",
                           "The board may wish to plan follow-up messages."]}
    res = core.generate_board_summary(f, stub(good))
    return res.source == "llm", f"source={res.source}"


@test("Board summary: AI inventing a figure is rejected -> template with only pandas figures")
def _():
    f = _facts()
    bad = {"title": "Summary", "paragraphs": [f"We raised {f['total_raised']} and reached 99 new schools."]}
    res = core.generate_board_summary(f, stub(bad))
    allowed = core._numbers_in(" ".join(str(v) for v in f.values() if v))
    ok = res.source == "template" and core._numbers_in(res.title + res.text) <= allowed
    return ok, f"source={res.source}; reasons={res.issues[:1]}"


@test("No API key committed anywhere in the repo")
def _():
    hits = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".toml", ".example", ".csv"} and ".git" not in p.parts:
            if re.search(r"gsk_[A-Za-z0-9]{20,}", p.read_text(errors="ignore")):
                hits.append(str(p))
    return not hits, "no key-like strings found" if not hits else str(hits)


def run_offline():
    rows, passed = [], 0
    for i, (name, fn) in enumerate(TESTS, start=1):
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"EXCEPTION {type(e).__name__}: {e}"
        passed += bool(ok)
        rows.append((i, name, "PASS" if ok else "FAIL", detail))
        print(f"{i:2d}. {'PASS' if ok else 'FAIL'}  {name}  [{detail}]")
    lines = ["# Test log", "",
             f"_Offline pipeline tests, run {datetime.date.today():%d %b %Y} with `python tests/run_tests.py`._", "",
             "## Part A - pipeline tests with a stub LLM (no network)", "",
             "These test pandas analytics, validation, placeholder insertion, the safety checks and every "
             "failure path using a fake LLM that returns good and deliberately bad output. "
             "They do **not** measure how well the real Groq model writes.", "",
             "| # | Test | Result | Detail |", "|---|------|--------|--------|"]
    lines += [f"| {i} | {n} | {r} | {d.replace('|', '/')} |" for i, n, r, d in rows]
    lines += ["", f"**Result: {passed}/{len(rows)} passed.**", "",
              "## Part B - live Groq tests and prompt improvement",
              "", "_Not run yet._ Run these with your own key, then paste the results here:", "",
              "```", "python tests/run_tests.py --live --prompt v1   # baseline", 
              "python tests/run_tests.py --live --prompt v2   # the ONE prompt change", "```", "",
              "Then write 2-3 honest sentences: did v2 help (compare the 'first-attempt pass' rates), "
              "stay the same, or get worse?", ""]
    (ROOT / "test-log.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{passed}/{len(rows)} passed -> test-log.md")
    return passed == len(rows)


def run_live(version):
    core.PROMPT_VERSION = version
    llm = core.make_groq_llm()
    picks = [("first-time individual", df[(df.first_time == "Yes") & df.campaign.notna() & (df.donor_type == "Individual")].iloc[i]) for i in range(3)]
    picks += [("repeat individual", df[(df.first_time == "No") & df.campaign.notna() & (df.donor_type == "Individual")].iloc[i]) for i in range(3)]
    picks += [("corporate", df[(df.donor_type == "Corporate") & (df.amount < core.LARGE_DONATION_THRESHOLD)].iloc[i]) for i in range(2)]
    picks += [("EDGE very large corporate", large_row), ("EDGE missing campaign", nocamp_row),
              ("EDGE missing campaign (2)", df[df.campaign.isna()].iloc[1]),
              ("repeat individual (extra)", df[(df.first_time == "No") & df.campaign.notna()].iloc[10]),
              ("first-time (extra)", df[(df.first_time == "Yes") & df.campaign.notna()].iloc[10])]
    rows, ai_ok, first_try = [], 0, 0
    for i, (kind, r) in enumerate(picks, start=1):
        res = core.generate_letter(r, llm, KNOWN, version)
        passed = res.source == "llm"
        ai_ok += passed
        first_try += passed and res.attempts == 1
        rows.append(f"| {i} | {kind} | {r['donation_id']} | {'PASS' if passed else 'FAIL'} | {res.attempts} | "
                    f"{('; '.join(res.llm_issues) or ' '.join(res.notes))[:120].replace('|', '/')} |")
        print(rows[-1])
    n = len(picks)
    out = [f"# Live test - prompt {version} - model {core.MODEL_NAME}", "",
           f"_Run {datetime.datetime.now():%d %b %Y %H:%M}._ PASS = the AI letter passed every check "
           "(template fallback counts as FAIL for the AI).", "",
           "| # | Case | Donation | Result | Attempts | Why AI output was rejected / notes |",
           "|---|------|----------|--------|----------|-----|", *rows, "",
           f"**AI pass: {ai_ok}/{n}. Passed on first attempt: {first_try}/{n}.**", ""]
    path = ROOT / f"test-log-live-{version}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nAI pass {ai_ok}/{n}, first attempt {first_try}/{n} -> {path.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    if a.live:
        run_live(a.prompt)
    else:
        sys.exit(0 if run_offline() else 1)
