"""Generate the synthetic sample dataset data/donations.csv (seeded, so it is reproducible).
All donor IDs are masked (D-001 ...). No real personal data is used."""
import random
from datetime import date, timedelta
import pandas as pd

random.seed(41)
CAMPAIGNS = ["Education", "Health", "Relief", "Livelihood", "Environment"]
WEIGHTS = [30, 25, 20, 15, 10]
START, END = date(2025, 7, 1), date(2025, 12, 31)

donors = {}
for i in range(1, 61):
    donors[f"D-{i:03d}"] = "Corporate" if i % 7 == 0 else "Individual"

rows = []
for n in range(1, 146):
    ref = random.choice(list(donors))
    dtype = donors[ref]
    if dtype == "Corporate":
        amount = random.choice([25000, 50000, 75000, 100000, 150000, 200000])
    else:
        amount = random.choice([500, 1000, 1000, 2000, 2500, 5000, 5000, 10000, 15000, 25000])
    d = START + timedelta(days=random.randint(0, (END - START).days))
    rows.append([ref, random.choices(CAMPAIGNS, WEIGHTS)[0], amount, d, dtype])

# Edge cases required by the brief
corp = next(r for r, t in donors.items() if t == "Corporate")
rows.append([corp, "Education", 1500000, date(2025, 11, 14), "Corporate"])   # very large corporate donation
rows.append(["D-004", None, 3000, date(2025, 10, 9), "Individual"])            # missing campaign
rows.append(["D-011", None, 1500, date(2025, 12, 3), "Individual"])            # missing campaign

df = pd.DataFrame(rows, columns=["donor_ref", "campaign", "amount", "donated_on", "donor_type"])
df = df.sort_values("donated_on", kind="stable").reset_index(drop=True)
df["donation_id"] = [f"DON-{i:04d}" for i in range(1, len(df) + 1)]
# first_time is derived chronologically: a donor's earliest gift is "Yes", later gifts "No"
df["first_time"] = (~df.duplicated("donor_ref")).map({True: "Yes", False: "No"})
df = df[["donation_id", "donor_ref", "campaign", "amount", "donated_on", "donor_type", "first_time"]]
df.to_csv("data/donations.csv", index=False)
print(f"Wrote data/donations.csv with {len(df)} rows")
