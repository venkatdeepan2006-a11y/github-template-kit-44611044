"""NGO Donation Insight & Thank-You Writer - Streamlit UI (run: streamlit run app.py)."""
import io
import zipfile

import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="NGO Donation Insight & Thank-You Writer", page_icon="💌", layout="wide")
SAMPLE_PATH = core.ROOT / "data" / "donations.csv"

st.title("💌 NGO Donation Insight & Thank-You Writer")
st.caption("Giving trends by campaign and month, plus warm, accurate thank-you letters in one click. "
           "All numbers are computed with pandas; the AI never sees amounts or names.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Data")
    uploaded = st.file_uploader("Upload donations CSV", type=["csv"])
    if uploaded is None:
        st.info("No file uploaded - using the sample dataset (data/donations.csv).")
    st.header("2. Letter details (optional)")
    ngo_name = st.text_input("NGO name", placeholder="Fills [NGO Name]")
    signatory = st.text_input("Signed by", placeholder="Fills [Signatory Name]")
    st.caption("[Donor Name] stays a placeholder: donor IDs are masked, so staff add real names "
               "from their own records before sending.")
    st.header("3. AI status")
    if core.get_api_key():
        st.success(f"Groq key found · model: {core.MODEL_NAME}")
    else:
        st.warning("No GROQ_API_KEY found. Letters and summaries will use safe templates. "
                   "Add the key to Streamlit secrets or a .env file.")

# ---------------------------------------------------------------- load + validate
try:
    if uploaded is not None:
        uploaded.seek(0)
    df, warns = core.load_and_validate(uploaded if uploaded is not None else SAMPLE_PATH)
except core.DataError as e:
    st.error(str(e))
    st.stop()
except FileNotFoundError:
    st.error("Sample file data/donations.csv was not found. Upload a CSV to continue.")
    st.stop()

known_campaigns = sorted(df["campaign"].dropna().unique().tolist())
k = core.kpis(df)

tab_data, tab_insights, tab_letters, tab_board = st.tabs(
    ["📄 Data", "📊 Insights", "✉️ Thank-you letters", "🧾 Board summary"])

# ---------------------------------------------------------------- data
with tab_data:
    for w in warns:
        st.warning(w)
    st.write(f"**{len(df)}** valid donations · **{k['donors']}** masked donors · "
             f"{df['donated_on'].min():%d %b %Y} to {df['donated_on'].max():%d %b %Y}")

    f1, f2, f3, f4 = st.columns(4)
    selected_months = f1.multiselect("Months", sorted(df["month"].unique()), key="data_filter_months")
    selected_campaigns = f2.multiselect("Campaigns", sorted(df["campaign_label"].unique()),
                                        key="data_filter_campaigns")
    donor_type = f3.selectbox("Donor type", ["All", "Individual", "Corporate"], key="data_filter_type")
    donor_status = f4.selectbox("Donor status", ["All", "First-time", "Repeat"], key="data_filter_status")

    min_amount, max_amount = float(df["amount"].min()), float(df["amount"].max())
    min_date, max_date = df["donated_on"].min().date(), df["donated_on"].max().date()
    r1, r2 = st.columns(2)
    if min_amount < max_amount:
        amount_step = min(1.0 if (df["amount"] % 1 == 0).all() else 0.01, max_amount - min_amount)
        amount_range = r1.slider(
            "Amount range (INR)", min_value=min_amount, max_value=max_amount,
            value=(min_amount, max_amount), step=amount_step, key="data_filter_amount_range",
        )
    else:
        amount_range = (min_amount, max_amount)
        r1.caption(f"Amount range: {core.format_inr(min_amount)}")
    date_range = r2.date_input(
        "Donation date range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date, key="data_filter_date_range",
    )
    if isinstance(date_range, (tuple, list)):
        start_date = date_range[0] if date_range else min_date
        end_date = date_range[1] if len(date_range) > 1 else max_date
    else:
        start_date = end_date = date_range

    filtered_df = df
    if selected_months:
        filtered_df = filtered_df[filtered_df["month"].isin(selected_months)]
    if selected_campaigns:
        filtered_df = filtered_df[filtered_df["campaign_label"].isin(selected_campaigns)]
    if donor_type != "All":
        filtered_df = filtered_df[filtered_df["donor_type"] == donor_type]
    if donor_status != "All":
        first_time_value = "Yes" if donor_status == "First-time" else "No"
        filtered_df = filtered_df[filtered_df["first_time"] == first_time_value]
    filtered_df = filtered_df[
        filtered_df["amount"].between(amount_range[0], amount_range[1])
        & filtered_df["donated_on"].dt.date.between(start_date, end_date)
    ]

    sort_options = {
        "Donation ID": "donation_id",
        "Donor reference": "donor_ref",
        "Campaign": "campaign_label",
        "Amount": "amount",
        "Donation date": "donated_on",
        "Donor type": "donor_type",
        "Donor status": "donor_status",
    }
    s1, s2, s3 = st.columns(3)
    sort_label = s1.selectbox("Sort by", list(sort_options), index=4, key="data_sort_column")
    sort_order = s2.selectbox("Sort order", ["Descending", "Ascending"], key="data_sort_order")
    group_label = s3.selectbox(
        "Group summary by", ["None", "Month", "Campaign", "Donor type", "Donor status"],
        key="data_group_by",
    )
    sort_source = filtered_df.assign(
        donor_status=filtered_df["first_time"].map({"Yes": "First-time", "No": "Repeat"})
    )
    sorted_df = sort_source.sort_values(
        sort_options[sort_label], ascending=(sort_order == "Ascending"), kind="stable"
    )
    st.caption(f"Showing {len(sorted_df)} of {len(df)} valid donations.")

    if group_label != "None":
        group_columns = {
            "Month": "month",
            "Campaign": "campaign_label",
            "Donor type": "donor_type",
        }
        group_col = group_columns.get(group_label)
        group_source = filtered_df
        if group_label == "Donor status":
            group_source = filtered_df.assign(
                donor_status=filtered_df["first_time"].map({"Yes": "First-time", "No": "Repeat"})
            )
            group_col = "donor_status"
        grouped = (group_source.groupby(group_col)["amount"]
                   .agg(donations="count", total="sum", average="mean")
                   .reset_index().sort_values("total", ascending=False))
        grouped["total"] = grouped["total"].map(core.format_inr)
        grouped["average"] = grouped["average"].map(core.format_inr)
        st.subheader(f"Donation summary by {group_label.lower()}")
        st.dataframe(grouped)

    st.dataframe(sorted_df[core.REQUIRED_COLUMNS])

# ---------------------------------------------------------------- insights
with tab_insights:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total raised", core.format_inr(k["total"]))
    c2.metric("Donations", k["gifts"])
    c3.metric("Average gift", core.format_inr(k["average"]))
    c4.metric("Repeat-donor rate", f"{k['repeat_rate']:.1f}%", help="Share of donations where first_time = No")
    by_c, by_m = core.totals_by_campaign(df), core.totals_by_month(df)
    left, right = st.columns(2)
    with left:
        st.subheader("Total by campaign (₹)")
        st.bar_chart(by_c.set_index("campaign_label")["total"])
        st.dataframe(by_c.assign(total=by_c["total"].map(core.format_inr),
                                 average=by_c["average"].map(core.format_inr)))
    with right:
        st.subheader("Total by month (₹)")
        st.bar_chart(by_m.set_index("month")["total"])
        st.dataframe(by_m.assign(total=by_m["total"].map(core.format_inr)))

# ---------------------------------------------------------------- letters
def show_letter(res: core.LetterResult, widget_key: str) -> None:
    if res.source == "llm":
        st.success("AI-written letter. Passed all checks: exact amount and campaign inserted by Python, "
                   "no other numbers, no impact promises.")
    else:
        st.warning("Template letter used (not AI-written).")
    for n in res.notes:
        st.info(n)
    if res.needs_review:
        st.warning(res.review_reason)
    text = core.personalise(f"Subject: {res.subject}\n\n{res.body}", ngo_name, signatory)
    st.text_area("Letter preview (editable)", text, height=330, key=widget_key)
    st.download_button("⬇️ Download this letter", text, file_name=f"letter_{res.donation_id}.txt",
                       key=widget_key + "_dl")


with tab_letters:
    st.subheader("One letter")
    ids = df["donation_id"].tolist()
    lookup = df.set_index("donation_id")

    def label(i: str) -> str:
        r = lookup.loc[i]
        return (f"{i} · {r['donor_ref']} · {core.format_inr(r['amount'])} · "
                f"{r['campaign_label']} · {'first-time' if r['first_time'] == 'Yes' else 'repeat'}")

    sel = st.selectbox("Choose a donation", ids, format_func=label)
    row = df[df["donation_id"] == sel].iloc[0]
    if pd.isna(row["campaign"]):
        st.info("This donation has no campaign recorded; the letter will thank the donor in general terms.")
    if row["amount"] >= core.LARGE_DONATION_THRESHOLD:
        st.warning("Very large donation: the letter will be flagged for human review.")
    if st.button("✍️ Generate thank-you letter", type="primary"):
        with st.spinner("Writing and checking the letter..."):
            st.session_state["single"] = core.generate_letter(row, core.make_groq_llm(), known_campaigns)
            st.session_state["single_n"] = st.session_state.get("single_n", 0) + 1
    if "single" in st.session_state:
        res = st.session_state["single"]
        show_letter(res, f"single_{res.donation_id}_{st.session_state['single_n']}")

    st.divider()
    st.subheader("Bulk letters")
    b1, b2, b3 = st.columns(3)
    months = b1.multiselect("Months", sorted(df["month"].unique()))
    camps = b2.multiselect("Campaigns", sorted(df["campaign_label"].unique()))
    max_n = b3.number_input("Max letters this run", 1, 50, 10,
                            help="Kept small to respect Groq free-tier limits.")
    subset = df
    if months:
        subset = subset[subset["month"].isin(months)]
    if camps:
        subset = subset[subset["campaign_label"].isin(camps)]
    if subset.empty:
        st.warning("No donations match these filters.")
    else:
        st.caption(f"{len(subset)} donations match; the first {min(int(max_n), len(subset))} will be written.")
    if st.button("✍️ Generate bulk letters", disabled=subset.empty):
        llm = core.make_groq_llm()
        batch, bar = subset.head(int(max_n)), st.progress(0.0)
        results = []
        for n, (_, r) in enumerate(batch.iterrows(), start=1):
            results.append(core.generate_letter(r, llm, known_campaigns))
            bar.progress(n / len(batch))
        st.session_state["bulk"] = results
    if st.session_state.get("bulk"):
        results = st.session_state["bulk"]
        summary = pd.DataFrame([{"donation_id": r.donation_id, "donor_ref": r.donor_ref, "source": r.source,
                                 "needs_review": r.needs_review, "notes": " | ".join(r.notes)} for r in results])
        n_ai = int((summary["source"] == "llm").sum())
        st.success(f"{len(results)} letters ready: {n_ai} AI-written, {len(results) - n_ai} template.")
        if summary["needs_review"].any():
            st.warning("Some letters are flagged for review (very large donations).")
        st.dataframe(summary)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for r in results:
                z.writestr(f"letter_{r.donation_id}.txt",
                           core.personalise(f"Subject: {r.subject}\n\n{r.body}", ngo_name, signatory))
            z.writestr("index.csv", summary.to_csv(index=False))
        st.download_button("⬇️ Download all letters (ZIP)", buf.getvalue(), file_name="thank_you_letters.zip",
                           mime="application/zip")
        pick = st.selectbox("Preview a letter", [r.donation_id for r in results], key="bulk_pick")
        show_letter(next(r for r in results if r.donation_id == pick), f"bulk_{pick}")

# ---------------------------------------------------------------- board summary
with tab_board:
    month = st.selectbox("Month", sorted(df["month"].unique(), reverse=True))
    raw, facts = core.month_facts(df, month)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raised", facts["total_raised"], facts["change_vs_previous_month"])
    m2.metric("Gifts", facts["number_of_gifts"])
    m3.metric("Average gift", facts["average_gift"])
    m4.metric("Top campaign", facts["top_campaign"])
    if st.button("✍️ Write board summary", type="primary"):
        with st.spinner("Writing and checking the summary..."):
            st.session_state["summary"] = (month, core.generate_board_summary(facts, core.make_groq_llm()))
    if "summary" in st.session_state:
        s_month, s = st.session_state["summary"]
        if s_month != month:
            st.caption(f"Showing the summary written for {s_month}.")
        st.success("AI-written summary. Every figure was checked against the pandas results."
                   if s.source == "llm" else "Template summary used (not AI-written).")
        for n in s.notes:
            st.info(n)
        st.subheader(s.title)
        st.write(s.text)
        st.download_button("⬇️ Download summary", f"{s.title}\n\n{s.text}\n", file_name=f"board_summary_{s_month}.txt")
