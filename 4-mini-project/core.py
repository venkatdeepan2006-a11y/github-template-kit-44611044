"""Core logic for the NGO Donation Insight & Thank-You Writer.

No Streamlit import at module level, so everything here can be unit-tested.

Design rules (from the brief):
  * pandas computes every count / total / average / filter - never the LLM.
  * Letters get the exact amount and campaign inserted BY PYTHON into placeholders;
    the amount is never even sent to the LLM.
  * Every AI output is checked; if it fails twice (or the API is down) a safe
    template letter is used instead, and the UI says so.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).parent
PROMPT_DIR = ROOT / "prompts"
MODEL_NAME = "qwen/qwen3.8-27b"                  # Groq-hosted Qwen model used by the app
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v2")
REQUIRED_COLUMNS = ["donation_id", "donor_ref", "campaign", "amount",
                    "donated_on", "donor_type", "first_time"]
LARGE_DONATION_THRESHOLD = 500_000               # INR - flagged for human review
UNSPECIFIED = "Unspecified"
MAX_ATTEMPTS = 2

# Qualitative, NGO-editable descriptions. Deliberately contain NO numbers and NO achievements.
CAMPAIGN_CONTEXT = {
    "education": "supports children's access to learning, school materials and mentoring",
    "health": "supports community health camps and access to basic medical care",
    "relief": "supports families affected by emergencies with essential supplies",
    "livelihood": "supports skills training and small-livelihood opportunities for families",
    "environment": "supports community-led environmental care activities",
}
DEFAULT_CONTEXT = "supports our mission and the communities we work with"

LLMFn = Callable[[str, str], str]   # (system_prompt, user_message) -> raw text


class DataError(Exception):
    """Problem with the uploaded CSV (shown to the user as-is)."""


class LLMError(Exception):
    """Problem calling the LLM (shown to the user as-is)."""


# --------------------------------------------------------------------------- #
# 1. Loading + validation
# --------------------------------------------------------------------------- #
def load_and_validate(source) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV (path or file-like) and return (clean_df, warnings). Raises DataError."""
    warnings: list[str] = []
    try:
        raw = pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty. Upload a CSV with a header row and donation records.")
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise DataError(f"This file could not be read as a CSV ({type(e).__name__}). "
                        "Please upload a valid donations CSV.")
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise DataError("Wrong file: missing required column(s): " + ", ".join(missing)
                        + ". Expected columns: " + ", ".join(REQUIRED_COLUMNS) + ".")
    if raw.empty:
        raise DataError("The CSV has the right columns but no donation rows.")

    df = raw[REQUIRED_COLUMNS].copy()
    for c in REQUIRED_COLUMNS:
        df[c] = df[c].astype(str).str.strip()

    def drop(mask: pd.Series, why: str) -> None:
        nonlocal df
        n = int(mask.sum())
        if n:
            warnings.append(f"{n} row(s) removed: {why}.")
            df = df[~mask]

    drop((df["donation_id"] == "") | df["donation_id"].duplicated(), "blank or duplicate donation_id")
    drop(df["donor_ref"] == "", "blank donor_ref")

    df["amount"] = pd.to_numeric(df["amount"].str.replace(",", "", regex=False), errors="coerce")
    drop(df["amount"].isna() | (df["amount"] <= 0), "amount missing, not a number, or not positive")

    df["donated_on"] = pd.to_datetime(df["donated_on"], errors="coerce")
    drop(df["donated_on"].isna(), "invalid donated_on date")

    ft = df["first_time"].str.lower().map({"yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
                                           "no": "No", "n": "No", "false": "No", "0": "No"})
    df["first_time"] = ft
    drop(df["first_time"].isna(), "first_time is not Yes/No")

    dt = df["donor_type"].str.title()
    bad_type = ~dt.isin(["Individual", "Corporate"])
    if int(bad_type.sum()):
        warnings.append(f"{int(bad_type.sum())} row(s) had an unknown donor_type and were treated as Individual.")
    df["donor_type"] = dt.where(~bad_type, "Individual")

    df["campaign"] = df["campaign"].where(df["campaign"] != "", None)
    n_missing = int(df["campaign"].isna().sum())
    if n_missing:
        warnings.append(f"{n_missing} donation(s) have no campaign; shown as '{UNSPECIFIED}' and "
                        "thanked in general terms.")
    df["campaign_label"] = df["campaign"].fillna(UNSPECIFIED)

    if df.empty:
        raise DataError("No valid rows remain after cleaning. Check the amount, date and first_time columns.")
    if len(df) < 100:
        warnings.append(f"Dataset has {len(df)} rows; the brief asks for at least 100.")

    df["month"] = df["donated_on"].dt.to_period("M").astype(str)
    return df.reset_index(drop=True), warnings


# --------------------------------------------------------------------------- #
# 2. Analytics (pandas only)
# --------------------------------------------------------------------------- #
def format_inr(amount: float) -> str:
    """Indian digit grouping: 1500000 -> ₹15,00,000 ; 1234.5 -> ₹1,234.50"""
    s = f"{abs(float(amount)):.2f}"
    whole, frac = s.split(".")
    head, tail = whole[:-3], whole[-3:]
    if head:
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head) + ","
    out = head + tail + ("" if frac == "00" else "." + frac)
    return ("-" if float(amount) < 0 else "") + "₹" + out


def kpis(df: pd.DataFrame) -> dict:
    return {
        "total": float(df["amount"].sum()),
        "gifts": int(len(df)),
        "average": float(df["amount"].mean()),
        "repeat_rate": float((df["first_time"] == "No").mean() * 100),   # % of gifts from repeat donors
        "donors": int(df["donor_ref"].nunique()),
    }


def totals_by_campaign(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("campaign_label")["amount"]
              .agg(total="sum", gifts="count", average="mean")
              .reset_index().sort_values("total", ascending=False).reset_index(drop=True))


def totals_by_month(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("month")["amount"].agg(total="sum", gifts="count")
              .reset_index().sort_values("month").reset_index(drop=True))


def month_facts(df: pd.DataFrame, month: str) -> tuple[dict, dict]:
    """Return (raw_numbers, printable_facts_for_llm) for one 'YYYY-MM' month."""
    cur = df[df["month"] == month]
    if cur.empty:
        raise DataError(f"No donations found for {month}.")
    prev_month = str(pd.Period(month, "M") - 1)
    prev = df[df["month"] == prev_month]
    total = float(cur["amount"].sum())
    by_campaign = cur.groupby("campaign_label")["amount"].sum().sort_values(ascending=False)
    change = None
    if not prev.empty and float(prev["amount"].sum()) > 0:
        change = (total - float(prev["amount"].sum())) / float(prev["amount"].sum()) * 100
    raw = {
        "month": month, "total": total, "gifts": int(len(cur)), "average": float(cur["amount"].mean()),
        "repeat_rate": float((cur["first_time"] == "No").mean() * 100),
        "first_time_gifts": int((cur["first_time"] == "Yes").sum()),
        "repeat_gifts": int((cur["first_time"] == "No").sum()),
        "top_campaign": str(by_campaign.index[0]), "top_campaign_total": float(by_campaign.iloc[0]),
        "largest_gift": float(cur["amount"].max()), "change_pct": change,
        "previous_month": prev_month if not prev.empty else None,
    }
    label = pd.Period(month, "M").strftime("%B %Y")
    facts = {
        "month_label": label,
        "total_raised": format_inr(raw["total"]),
        "number_of_gifts": str(raw["gifts"]),
        "average_gift": format_inr(raw["average"]),
        "repeat_donor_share_of_gifts": f"{raw['repeat_rate']:.1f}%",
        "first_time_gifts": str(raw["first_time_gifts"]),
        "repeat_gifts": str(raw["repeat_gifts"]),
        "top_campaign": raw["top_campaign"],
        "top_campaign_total": format_inr(raw["top_campaign_total"]),
        "largest_single_gift": format_inr(raw["largest_gift"]),
        "change_vs_previous_month": None if change is None else f"{change:+.1f}%",
        "previous_month_label": None if raw["previous_month"] is None
        else pd.Period(prev_month, "M").strftime("%B %Y"),
    }
    return raw, facts


# --------------------------------------------------------------------------- #
# 3. Safety checks for AI text
# --------------------------------------------------------------------------- #
PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_]+)\s*\}\}")
ALLOWED_PLACEHOLDERS = {"AMOUNT", "CAMPAIGN", "DATE"}
NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundreds?|thousands?|lakhs?|crores?|millions?|billions?|dozens?|"
    r"percent|per cent)\b", re.I)
OVERCLAIM = re.compile(
    r"(guarantee|eradicat|eliminat|ensur(e|es|ed|ing) that"
    r"|\b(will|would) (change|transform|save|end|solve|rebuild)"
    r"|\b(has|have|had) (helped|changed|transformed|saved|built|provided|educated|fed|improved|reached|rebuilt)"
    r"|\bsaved (lives|many)|\bevery (child|children|family|families|person|life|student)"
    r"|\ball (children|families|our beneficiaries))", re.I)


def _plain_issues(text: str) -> list[str]:
    """Digits / number words / overclaims in text that has placeholders removed."""
    stripped = PLACEHOLDER_RE.sub(" ", text)
    issues = []
    if re.search(r"\d", stripped):
        issues.append("contains digits")
    if NUMBER_WORDS.search(stripped):
        issues.append("contains a number word")
    if OVERCLAIM.search(stripped):
        issues.append("overstates what the NGO achieved or promises an outcome")
    unknown = {p.upper() for p in PLACEHOLDER_RE.findall(text)} - ALLOWED_PLACEHOLDERS
    if unknown:
        issues.append("unknown placeholder(s): " + ", ".join(sorted(unknown)))
    return issues


def check_letter_parts(subject: str, paragraphs: list[str], has_campaign: bool,
                       known_campaigns: list[str]) -> list[str]:
    """Return a list of problems (empty list = letter is safe)."""
    issues = [f"subject {i}" for i in _plain_issues(subject)]
    body = "\n".join(paragraphs)
    issues += [f"body {i}" for i in _plain_issues(body)]
    found = [p.upper() for p in PLACEHOLDER_RE.findall(body)]
    if found.count("AMOUNT") != 1:
        issues.append("body must contain {{AMOUNT}} exactly once")
    if has_campaign and found.count("CAMPAIGN") != 1:
        issues.append("body must contain {{CAMPAIGN}} exactly once")
    if found.count("DATE") > 1:
        issues.append("body uses {{DATE}} more than once")
    if not has_campaign:
        if "CAMPAIGN" in found or "CAMPAIGN" in [p.upper() for p in PLACEHOLDER_RE.findall(subject)]:
            issues.append("uses {{CAMPAIGN}} but no campaign is recorded")
        stripped = PLACEHOLDER_RE.sub(" ", subject + "\n" + body)
        for name in known_campaigns:
            if name != UNSPECIFIED and re.search(rf"\b{re.escape(name)}\b", stripped, re.I):
                issues.append(f"names a campaign ('{name}') that is not recorded for this donation")
    return issues


def _numbers_in(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".") for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


# --------------------------------------------------------------------------- #
# 4. LLM access (Groq only)
# --------------------------------------------------------------------------- #
def get_api_key() -> str | None:
    """st.secrets first (Streamlit Cloud), then environment / .env. Never hardcoded."""
    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY") or None


def _explain(exc: Exception) -> str:
    name = type(exc).__name__
    if "Authentication" in name or "PermissionDenied" in name:
        return "Groq rejected the API key. Check GROQ_API_KEY."
    if "RateLimit" in name:
        return "Groq rate limit reached. Wait a minute and try again."
    if "Timeout" in name or "Connection" in name:
        return "Could not reach Groq (network problem or timeout)."
    return f"Groq API error ({name})."


def make_groq_llm(api_key: str | None = None, model: str = MODEL_NAME,
                  temperature: float = 0.4, timeout: float = 30.0) -> LLMFn:
    """Return a function (system, user) -> text. It raises LLMError when it cannot answer."""
    key = api_key or get_api_key()
    if not key:
        def no_key(system: str, user: str) -> str:
            raise LLMError("GROQ_API_KEY not found. Add it to Streamlit secrets or a .env file.")
        return no_key

    from groq import Groq
    client = Groq(api_key=key, timeout=timeout)

    def call(system: str, user: str) -> str:
        try:
            resp = client.chat.completions.create(
                model=model, temperature=temperature,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}])
            content = resp.choices[0].message.content
        except Exception as e:  # noqa: BLE001 - mapped to a friendly message
            raise LLMError(_explain(e)) from e
        if not content or not content.strip():
            raise LLMError("The model returned an empty response.")
        return content

    return call


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


def parse_json_object(raw: str) -> dict | None:
    txt = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        data = json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


# --------------------------------------------------------------------------- #
# 5. Thank-you letters
# --------------------------------------------------------------------------- #
@dataclass
class LetterResult:
    donation_id: str
    donor_ref: str
    subject: str
    body: str                      # still contains [Donor Name] [Signatory Name] [NGO Name]
    source: str                    # "llm" or "template"
    attempts: int = 0
    notes: list[str] = field(default_factory=list)       # messages for the UI
    llm_issues: list[str] = field(default_factory=list)  # why AI attempts were rejected
    needs_review: bool = False
    review_reason: str = ""


def letter_inputs(row) -> dict:
    campaign = None if pd.isna(row["campaign"]) else str(row["campaign"])
    amount = float(row["amount"])
    return {
        "donation_id": str(row["donation_id"]), "donor_ref": str(row["donor_ref"]),
        "donor_type": str(row["donor_type"]), "first_time": str(row["first_time"]) == "Yes",
        "campaign": campaign,
        "campaign_context": CAMPAIGN_CONTEXT.get((campaign or "").lower(), DEFAULT_CONTEXT) if campaign else None,
        "amount": amount, "date": pd.Timestamp(row["donated_on"]),
        "large": amount >= LARGE_DONATION_THRESHOLD,
    }


def letter_system_prompt(first_time: bool, version: str | None = None) -> str:
    version = version or PROMPT_VERSION
    tone = load_prompt("tone_first_time.txt" if first_time else "tone_repeat.txt")
    return load_prompt(f"letter_system_{version}.txt") + "\n\n" + tone


def llm_payload(info: dict) -> dict:
    """The ONLY data sent to the LLM for a letter: masked ID, type, status, campaign. No amount, no names."""
    return {"donor_ref": info["donor_ref"], "donor_type": info["donor_type"],
            "donor_status": "first-time donor" if info["first_time"] else "repeat donor",
            "campaign": info["campaign"], "campaign_context": info["campaign_context"]}


def _fill(text: str, info: dict) -> str:
    values = {"AMOUNT": format_inr(info["amount"]),
              "CAMPAIGN": info["campaign"] or "",
              "DATE": f"{info['date'].day} {info['date']:%B %Y}"}
    return PLACEHOLDER_RE.sub(lambda m: values.get(m.group(1).upper(), m.group(0)), text)


def _assemble(paragraphs: list[str]) -> str:
    return ("Dear [Donor Name],\n\n" + "\n\n".join(paragraphs)
            + "\n\nWith gratitude,\n[Signatory Name]\n[NGO Name]")


def template_letter_parts(info: dict) -> tuple[str, list[str]]:
    corp = info["donor_type"] == "Corporate"
    who = "your organisation" if corp else "you"
    where = " to our {{CAMPAIGN}} campaign" if info["campaign"] else ""
    welcome = (" Welcome to our community of supporters; we are delighted to have " + who + " with us."
               if info["first_time"] else " We are deeply grateful for the continued support of " + who + ".")
    p1 = f"Thank you for your generous donation of {{{{AMOUNT}}}}{where}, received on {{{{DATE}}}}.{welcome}"
    ctx = info["campaign_context"]
    p2 = (f"Our {{{{CAMPAIGN}}}} campaign {ctx}, and your gift is a meaningful part of that work."
          if info["campaign"] else "Your gift supports our work and the communities we serve, and we are grateful for it.")
    p3 = ("We will be glad to keep " + who + " updated on our work."
          if info["first_time"] else "Thank you for standing with us once again.")
    return "Thank you for your generous gift", [p1, p2, p3]


def _parse_letter(raw: str) -> tuple[tuple[str, list[str]] | None, list[str]]:
    data = parse_json_object(raw)
    if data is None:
        return None, ["output was not valid JSON"]
    subject, paras = data.get("subject"), data.get("paragraphs")
    if not isinstance(subject, str) or not subject.strip():
        return None, ["JSON has no 'subject' text"]
    if (not isinstance(paras, list) or not 1 <= len(paras) <= 5
            or not all(isinstance(p, str) and p.strip() for p in paras)):
        return None, ["JSON 'paragraphs' must be a list of 1-5 non-empty strings"]
    return (subject.strip(), [p.strip() for p in paras]), []


def generate_letter(row, llm: LLMFn, known_campaigns: list[str],
                    version: str | None = None) -> LetterResult:
    """Never raises. Falls back to a safe template letter and explains why in .notes."""
    info = letter_inputs(row)
    system = letter_system_prompt(info["first_time"], version)
    user = json.dumps(llm_payload(info), ensure_ascii=False)
    res = LetterResult(info["donation_id"], info["donor_ref"], "", "", "template")
    if info["large"]:
        res.needs_review = True
        res.review_reason = (f"Very large donation ({format_inr(info['amount'])}): "
                             "please review the letter and confirm recognition wishes before sending.")
    if not info["campaign"]:
        res.notes.append("No campaign recorded - the letter thanks the donor in general terms.")

    message = user
    for attempt in range(1, MAX_ATTEMPTS + 1):
        res.attempts = attempt
        try:
            raw = llm(system, message)
        except LLMError as e:
            res.notes.append(f"AI unavailable: {e} A safe template letter was used instead.")
            break
        parsed, issues = _parse_letter(raw)
        if parsed:
            issues = check_letter_parts(parsed[0], parsed[1], bool(info["campaign"]), known_campaigns)
        if not issues:
            res.subject, res.body, res.source = _fill(parsed[0], info), _fill(_assemble(parsed[1]), info), "llm"
            return res
        res.llm_issues += [f"attempt {attempt}: {i}" for i in issues]
        message = (user + "\n\nYour previous answer was rejected for these reasons: "
                   + "; ".join(issues) + ". Rewrite it and follow every rule.")
    else:
        res.notes.append("The AI draft failed safety checks twice, so a safe template letter was used. "
                         "Reasons: " + "; ".join(res.llm_issues))

    subject, paras = template_letter_parts(info)
    res.subject, res.body = _fill(subject, info), _fill(_assemble(paras), info)
    return res


def personalise(text: str, ngo_name: str = "", signatory: str = "") -> str:
    """Fill the optional [NGO Name] / [Signatory Name] placeholders; [Donor Name] stays (IDs are masked)."""
    if ngo_name.strip():
        text = text.replace("[NGO Name]", ngo_name.strip())
    if signatory.strip():
        text = text.replace("[Signatory Name]", signatory.strip())
    return text


# --------------------------------------------------------------------------- #
# 6. Board summary
# --------------------------------------------------------------------------- #
@dataclass
class SummaryResult:
    title: str
    text: str
    source: str                     # "llm" or "template"
    notes: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def template_summary(facts: dict) -> tuple[str, list[str]]:
    p1 = (f"In {facts['month_label']} the NGO received {facts['number_of_gifts']} gifts totalling "
          f"{facts['total_raised']}, an average of {facts['average_gift']} per gift. "
          f"The largest single gift was {facts['largest_single_gift']}.")
    if facts["change_vs_previous_month"]:
        p1 += (f" Total giving changed by {facts['change_vs_previous_month']} compared with "
               f"{facts['previous_month_label']}.")
    p2 = (f"{facts['first_time_gifts']} gifts came from first-time donors and {facts['repeat_gifts']} from repeat "
          f"donors ({facts['repeat_donor_share_of_gifts']} of gifts). The top campaign was "
          f"{facts['top_campaign']}, with {facts['top_campaign_total']}.")
    p3 = "The board may wish to review the donor mix and plan follow-up thank-you and update messages."
    return f"Fundraising summary: {facts['month_label']}", [p1, p2, p3]


def generate_board_summary(facts: dict, llm: LLMFn) -> SummaryResult:
    """Never raises. Numbers in AI text must all come from `facts`, otherwise the template is used."""
    system = load_prompt("board_summary.txt")
    user = json.dumps({"facts": facts}, ensure_ascii=False)
    allowed = _numbers_in(" ".join(str(v) for v in facts.values() if v))
    res = SummaryResult("", "", "template")
    message = user
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw = llm(system, message)
        except LLMError as e:
            res.notes.append(f"AI unavailable: {e} A template summary was used instead.")
            break
        data = parse_json_object(raw)
        issues: list[str] = []
        if not data or not isinstance(data.get("title"), str) or not isinstance(data.get("paragraphs"), list) \
                or not data["paragraphs"] or not all(isinstance(p, str) and p.strip() for p in data["paragraphs"]):
            issues.append("output was not the expected JSON (title + paragraphs)")
        else:
            text = data["title"] + "\n" + "\n".join(data["paragraphs"])
            extra = _numbers_in(text) - allowed
            if extra:
                issues.append("contains figures not supplied by pandas: " + ", ".join(sorted(extra)))
            if OVERCLAIM.search(text):
                issues.append("overstates achievements or promises outcomes")
        if not issues:
            res.title, res.text, res.source = data["title"].strip(), "\n\n".join(p.strip() for p in data["paragraphs"]), "llm"
            return res
        res.issues += [f"attempt {attempt}: {i}" for i in issues]
        message = user + "\n\nYour previous answer was rejected: " + "; ".join(issues) + ". Rewrite it."
    else:
        res.notes.append("The AI summary failed checks twice, so a template summary was used. Reasons: "
                         + "; ".join(res.issues))
    title, paras = template_summary(facts)
    res.title, res.text = title, "\n\n".join(paras)
    return res
