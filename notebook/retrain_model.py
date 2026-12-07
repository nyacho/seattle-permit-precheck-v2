# Seattle Permit Precheck: version 2 analysis as a plain script (generated from seattle_permit_corrections.ipynb).
# Usage: python retrain_model.py   (set PLAN_REVIEW_PATH / BUILDING_PERMITS_PATH env vars to reuse saved CSVs)


import os
import re
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
                             brier_score_loss)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
RANDOM_STATE = 42

# Chart style used throughout
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})
BLUE = "#2F5D8A"
ORANGE = "#D9822B"
GREY = "#9AA5B1"


# ---- Option 1: type the paths to your CSVs here (leave blank to auto-detect) ----
PLAN_REVIEW_PATH = os.environ.get("PLAN_REVIEW_PATH", "")        # e.g. "/content/drive/MyDrive/MSIS/Plan_Review_20261123.csv"
BUILDING_PERMITS_PATH = os.environ.get("BUILDING_PERMITS_PATH", "")   # e.g. "/content/drive/MyDrive/MSIS/Building_Permits_20261123.csv"
MOUNT_GOOGLE_DRIVE = False   # set True if the CSVs are in your Google Drive

import glob

def csv_kind(path):
    # Read only the header row and decide which dataset this file is
    try:
        cols = {re.sub(r"[^a-z0-9]", "", c.lower()) for c in pd.read_csv(path, nrows=0).columns}
    except Exception:
        return None
    if {"permitnum", "reviewcycle", "reviewresultdesc"} <= cols:
        return "plan_review"
    if {"permitnum", "estprojectcost"} <= cols:
        return "building_permits"
    return None

def find_csvs(folders):
    found = {}
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for path in glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)[:500]:
            kind = csv_kind(path)
            if kind and kind not in found:
                found[kind] = path
    return found

paths = {}
if PLAN_REVIEW_PATH:
    paths["plan_review"] = PLAN_REVIEW_PATH
if BUILDING_PERMITS_PATH:
    paths["building_permits"] = BUILDING_PERMITS_PATH

# ---- Option 2: look for the files automatically ----
if MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
search_folders = [os.getcwd(), "/content", "/content/drive/MyDrive"]
for kind, path in find_csvs(search_folders).items():
    paths.setdefault(kind, path)

# ---- Option 3: upload box (Colab only) ----
if len(paths) < 2:
    try:
        from google.colab import files
        print("Could not find both CSVs. Choose the Plan Review and Building Permits CSV files to upload:")
        for name in files.upload():
            kind = csv_kind(name)
            if kind:
                paths.setdefault(kind, name)
    except ImportError:
        pass

# ---- Option 4: download from the data.seattle.gov API (SODA) ----
# The old "rows.csv?accessType=DOWNLOAD" export links are deprecated by the portal, so we page
# through each dataset's API endpoint instead (50,000 rows per request, no API key needed).
SODA_DATASETS = {"plan_review": "tqk8-y2z5", "building_permits": "76t5-zqzr"}

def soda_download(dataset_id, out_path, page_size=50000):
    import urllib.parse
    parts, offset = [], 0
    while True:
        query = urllib.parse.urlencode({"$limit": page_size, "$offset": offset, "$order": ":id"})
        url = f"https://data.seattle.gov/resource/{dataset_id}.csv?{query}"
        part = pd.read_csv(url, low_memory=False)
        parts.append(part)
        print(f"  rows {offset:,}-{offset + len(part):,}")
        if len(part) < page_size:
            break
        offset += page_size
    pd.concat(parts, ignore_index=True).to_csv(out_path, index=False)

for kind, dataset_id in SODA_DATASETS.items():
    if kind not in paths:
        try:
            print(f"Downloading {kind} ({dataset_id}) from the data.seattle.gov API ...")
            soda_download(dataset_id, f"{kind}.csv")
            paths[kind] = f"{kind}.csv"
        except Exception as err:
            print(f"  download failed: {err}")

assert "building_permits" in paths, "Missing the Building Permits CSV. Set the path at the top of this cell."
if "plan_review" not in paths:
    print("No Plan Review CSV found: the notebook will run in permits-only mode (see section 3).")
for kind, path in paths.items():
    print(f"{kind:17s} -> {path} ({os.path.getsize(path)/1e6:.1f} MB)")


def clean_col(name):
    # 'PermitNum' -> 'permitnum', 'Development Site' -> 'developmentsite'
    return re.sub(r"[^a-z0-9]", "", name.lower())

review_raw = (pd.read_csv(paths["plan_review"], low_memory=False) if "plan_review" in paths else pd.DataFrame())
permits_raw = pd.read_csv(paths["building_permits"], low_memory=False)
review_raw.columns = [clean_col(c) for c in review_raw.columns]
permits_raw.columns = [clean_col(c) for c in permits_raw.columns]

PERMITS_ONLY = len(review_raw) == 0
if PERMITS_ONLY:
    # The Plan Review export came through empty (or was not provided). Building Permits carries its own
    # review summary per permit (number of review cycles, review dates, city review days), so we build
    # one "review record" per permit from it. More than one review cycle = the city asked for corrections.
    # What is lost: which review teams saw each permit, and SDCI's complexity rating.
    bp = permits_raw.copy()
    bp["_cycles"] = pd.to_numeric(bp["numberreviewcycles"], errors="coerce")
    bp = bp[bp["planreviewcompletedate"].notna() & (bp["_cycles"] >= 1)]
    keep_cols = ["permitnum", "permitclass", "permitclassmapped", "permittypemapped", "permittypedesc", "description",
                 "totaldaysplanreview", "daysinitialplanreview", "daysplanreviewcity", "daysoutcorrections",
                 "numberreviewcycles", "applieddate", "initialreviewcompletedate", "planreviewcompletedate",
                 "relatedmup", "housingunitsremoved", "housingunitsadded", "housingunits", "zoning",
                 "dwellingunittype", "standardplan", "originalzip", "contractorcompanyname", "latitude",
                 "longitude", "housingcategory"]
    review_raw = bp[[c for c in keep_cols if c in bp.columns]].copy()
    review_raw["reviewcycle"] = 1
    review_raw["reviewtype"] = "All reviews"
    review_raw["reviewteam"] = "All reviews"
    review_raw["reviewteamassigndate"] = review_raw["applieddate"]
    review_raw["reviewerfinishdate"] = review_raw["planreviewcompletedate"]
    review_raw["reviewresultdesc"] = np.where(bp["_cycles"] >= 2, "Corrections Required", "Approved")
    for c in ["reviewcomplexitydesc", "reviewpriority", "greenbuildingproject"]:
        review_raw[c] = np.nan
    review_raw = review_raw.reset_index(drop=True)
    print("PERMITS-ONLY MODE: Plan Review has no rows, so review outcomes come from Building Permits.")
    print(f"  {len(review_raw):,} permits with a completed plan review and at least one review cycle.")

print(f"Plan Review:      {review_raw.shape[0]:,} rows x {review_raw.shape[1]} columns")
print(f"Building Permits: {permits_raw.shape[0]:,} rows x {permits_raw.shape[1]} columns")
print(f"Distinct permits in Plan Review: {review_raw['permitnum'].nunique():,}")
review_raw.head(3)


# ---- Data manifest: what this run used, so the numbers can be traced and reproduced ----
import hashlib, json
def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()
manifest = {kind: {"file": os.path.basename(p), "bytes": os.path.getsize(p), "md5": file_md5(p),
                   "rows": int(len(review_raw) if kind == "plan_review" else len(permits_raw))}
            for kind, p in paths.items()}
with open("data_manifest.json", "w") as fh:
    json.dump(manifest, fh, indent=2)
pd.DataFrame(manifest).T


def to_date(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")

date_cols_review = ["reviewteamassigndate", "reviewerassigndate", "reviewerfinishdate", "applieddate",
                    "initialreviewcompletedate", "planreviewcompletedate", "readyissuedate", "issueddate"]
for c in date_cols_review:
    if c in review_raw.columns:
        review_raw[c] = to_date(review_raw[c])
for c in ["applieddate", "issueddate", "completeddate"]:
    if c in permits_raw.columns:
        permits_raw[c] = to_date(permits_raw[c])

num_cols_review = ["reviewcycle", "totaldaysplanreview", "daysinitialplanreview", "daysplanreviewcity",
                   "daysoutcorrections", "numberreviewcycles", "housingunitsremoved", "housingunitsadded",
                   "housingunits", "latitude", "longitude"]
for c in num_cols_review:
    if c in review_raw.columns:
        review_raw[c] = pd.to_numeric(review_raw[c], errors="coerce")
permits_raw["estprojectcost"] = pd.to_numeric(permits_raw.get("estprojectcost"), errors="coerce")

audit = []
audit.append(("Plan Review: negative 'days in plan review'", int((review_raw["totaldaysplanreview"] < 0).sum())))
audit.append(("Plan Review: applied dates before 2000 (placeholders)", int((review_raw["applieddate"] < "2000-01-01").sum())))
audit.append(("Building Permits: applied dates before 2000", int((permits_raw["applieddate"] < "2000-01-01").sum())))
audit.append(("Building Permits: cost <= $0", int((permits_raw["estprojectcost"] <= 0).sum())))
audit.append(("Building Permits: cost > $1 billion", int((permits_raw["estprojectcost"] > 1e9).sum())))
audit.append(("Building Permits: cost missing", int(permits_raw["estprojectcost"].isna().sum())))
print(pd.DataFrame(audit, columns=["Issue", "Rows"]).to_string(index=False))

# Missingness of key fields in Plan Review
miss = (review_raw.isna().mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
miss.head(15).sort_values().plot.barh(ax=ax, color=BLUE)
ax.set_xlabel("% of rows missing")
ax.set_title("Plan Review: 15 most incomplete columns")
plt.tight_layout(); plt.show()


rv = review_raw.copy()
rv = rv[rv["permitnum"].notna()]
DATA_END = pd.Timestamp("2026-12-01")   # frozen so reruns reproduce the deck; see the markdown above
rv = rv[rv["applieddate"] >= "2018-01-01"]  # review-day fields are reliable from 2018 on
rv = rv[rv["applieddate"] <= DATA_END]
rv.loc[rv["planreviewcompletedate"] > DATA_END, "planreviewcompletedate"] = pd.NaT  # finished after the data date = not finished yet

# ---- Target, built per permit ----
MIN_REVIEW_CYCLES = 3   # 3 cycles = initial review + two rounds of corrections

rv["is_correction"] = (rv["reviewresultdesc"].astype(str).str.strip().str.lower() == "corrections required").astype(int)
target = rv.groupby("permitnum").agg(
    any_correction=("is_correction", "max"),
    max_cycle=("reviewcycle", "max"),
    review_done=("planreviewcompletedate", lambda s: s.notna().any()),
    review_complete_date=("planreviewcompletedate", "max"),
    applieddate=("applieddate", "min"),
    city_days=("daysplanreviewcity", "max"),
    n_cycles=("numberreviewcycles", "max"),
)
target["n_cycles"] = target["n_cycles"].fillna(target["max_cycle"])
target["needs_corrections"] = (target["n_cycles"] >= MIN_REVIEW_CYCLES).astype(int)

# ---- Censoring filter ----
data_end = DATA_END
cutoff = data_end - pd.Timedelta(days=365)
print(f"Data runs to {data_end.date()}. Keeping applications on or before {cutoff.date()} with completed review.")
keep = target[(target["review_done"]) & (target["applieddate"] <= cutoff)].index
print(f"Permits after filters: {len(keep):,} (from {target.shape[0]:,})")


# ---- Features known at intake ----
rv_keep = rv[rv["permitnum"].isin(keep)]

# Permit-level descriptive fields, taken from cycle-1 rows only so that permits with more
# review cycles do not get more chances to fill in a field (that would leak the outcome)
c1 = rv_keep[rv_keep["reviewcycle"] == 1]

# Routing features must also be known at intake. About 1 in 5 cycle-1 review tasks is assigned weeks after
# the application, often because a reviewer found a problem; counting those would leak the outcome.
# So routing and complexity only use review tasks assigned within INTAKE_DAYS of the application date.
INTAKE_DAYS = 7
_lag = (c1["reviewteamassigndate"] - c1["applieddate"]).dt.days
c1_route = c1[_lag.isna() | (_lag <= INTAKE_DAYS)]
static_cols = ["permitclass", "permitclassmapped", "permittypemapped", "permittypedesc", "housingunitsadded",
               "housingunitsremoved", "housingcategory", "zoning", "dwellingunittype", "standardplan",
               "relatedmup", "contractorcompanyname", "greenbuildingproject", "reviewpriority",
               "originalzip", "latitude", "longitude"]
static_cols = [c for c in static_cols if c in rv_keep.columns]
perm = c1.groupby("permitnum")[static_cols].first().reindex(keep)

# Zoning sometimes repeats the same code ("NR3, NR3"); keep each code once, and treat "UNKNOWN" as missing
def clean_zoning(z):
    if pd.isna(z):
        return z
    parts = [t.strip() for t in str(z).split(",") if t.strip() and t.strip().upper() != "UNKNOWN"]
    return ", ".join(dict.fromkeys(parts)) if parts else np.nan
perm["zoning"] = perm["zoning"].map(clean_zoning)

# Yes/no flags from sparse text fields
perm["has_related_landuse"] = perm["relatedmup"].notna().astype(int)
perm["has_contractor"] = perm["contractorcompanyname"].notna().astype(int)
contractor_name = perm["contractorcompanyname"].astype("object").where(perm["contractorcompanyname"].notna())
contractor_name = contractor_name.str.upper().str.strip()  # saved for the contractor-history features in 5c
perm["is_green_building"] = perm["greenbuildingproject"].notna().astype(int)
perm["has_priority"] = perm["reviewpriority"].notna().astype(int)
perm["standard_dadu_plan"] = perm["standardplan"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes", "y"]).astype(int)
perm = perm.drop(columns=["relatedmup", "contractorcompanyname", "greenbuildingproject", "reviewpriority", "standardplan"])

# Routing at intake: which review teams the permit was sent to in cycle 1
perm["n_review_types"] = c1_route.groupby("permitnum")["reviewtype"].nunique()
top_types = c1_route["reviewtype"].value_counts().head(10).index
routing = pd.crosstab(c1_route["permitnum"], c1_route["reviewtype"])[top_types].clip(upper=1).reindex(keep).fillna(0)
routing.columns = ["review_" + clean_col(str(c)) for c in routing.columns]
perm = perm.join(routing)
perm["complexity"] = c1_route.sort_values("reviewteamassigndate").groupby("permitnum")["reviewcomplexitydesc"].first()

# Timing
perm = perm.join(target[["applieddate", "needs_corrections"]])
perm["applied_year"] = perm["applieddate"].dt.year
perm["applied_month"] = perm["applieddate"].dt.month

# Workload: how many permits (all permits, not just kept ones) applied in the 30 days before this one
all_dates = np.sort(target["applieddate"].dropna().values)
d = perm["applieddate"].values
perm["backlog_30d"] = np.searchsorted(all_dates, d) - np.searchsorted(all_dates, d - np.timedelta64(30, "D"))

# ---- Join estimated project cost from Building Permits ----
cost = permits_raw[["permitnum", "estprojectcost"]].drop_duplicates("permitnum").set_index("permitnum")
perm = perm.join(cost)
perm.loc[perm["estprojectcost"] <= 0, "estprojectcost"] = np.nan
cap = perm["estprojectcost"].quantile(0.995)
perm["estprojectcost"] = perm["estprojectcost"].clip(upper=cap)
perm["log_cost"] = np.log10(perm["estprojectcost"] + 1)
perm["cost_missing"] = perm["estprojectcost"].isna().astype(int)
print(f"Cost matched for {perm['estprojectcost'].notna().mean():.0%} of permits; capped at ${cap:,.0f}")

perm["originalzip"] = perm["originalzip"].astype(str).str.extract(r"(\d{5})")[0]
df = perm.reset_index()
print(f"\nModeling table: {df.shape[0]:,} permits x {df.shape[1]} columns")
df.head()


SMOOTH_K = 5  # how many "average" permits to blend in for contractors with little history

# Every permit whose review finished: outcome + completion date (the history pool)
hist = target[target["review_done"] & target["review_complete_date"].notna()][["review_complete_date", "needs_corrections"]].copy()

# Citywide correction rate known at each moment (only reviews finished before that moment)
city = hist.sort_values("review_complete_date")
city_dates = city["review_complete_date"].values
city_cum = np.cumsum(city["needs_corrections"].values)

def citywide_rate_before(dates):
    idx = np.searchsorted(city_dates, dates, side="left")
    rate_known = np.where(idx > 0, city_cum[np.maximum(idx - 1, 0)] / np.maximum(idx, 1), np.nan)
    return np.where(np.isnan(rate_known), hist["needs_corrections"].mean(), rate_known)

# Contractor name for every permit in the history pool (cycle-1 rows, same as the main table)
c1_all = rv[rv["reviewcycle"] == 1]
name_all = c1_all.groupby("permitnum")["contractorcompanyname"].first().str.upper().str.strip()
hist = hist.join(name_all.rename("contractor"))

prior_n = pd.Series(0, index=df["permitnum"].values, dtype=float)
prior_corr = pd.Series(0, index=df["permitnum"].values, dtype=float)
lookup = df.set_index("permitnum")["applieddate"]
names_now = contractor_name.reindex(df["permitnum"].values)

for name, grp in hist.dropna(subset=["contractor"]).groupby("contractor"):
    mine = names_now[names_now == name].index
    if len(mine) == 0:
        continue
    g = grp.sort_values("review_complete_date")
    done_dates = g["review_complete_date"].values
    cum = np.cumsum(g["needs_corrections"].values)
    idx = np.searchsorted(done_dates, lookup.loc[mine].values, side="left")
    prior_n.loc[mine] = idx
    prior_corr.loc[mine] = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0)

city_rate_then = citywide_rate_before(lookup.values)
df["contractor_prior_permits"] = prior_n.values
df["contractor_prior_corr_rate"] = (prior_corr.values + SMOOTH_K * city_rate_then) / (prior_n.values + SMOOTH_K)
df["contractor_repeat"] = (df["contractor_prior_permits"] > 0).astype(int)

print(f"Permits with a named contractor: {df['has_contractor'].mean():.1%}")
print(f"Permits whose contractor had earlier finished reviews: {df['contractor_repeat'].mean():.1%}")
print(f"Distinct contractors: {names_now.nunique():,}")


# Does contractor experience relate to correction risk?
sub = df[df["has_contractor"] == 1].copy()
bins = [-1, 0, 2, 9, 49, np.inf]
labels = ["First permit", "1-2 prior", "3-9 prior", "10-49 prior", "50+ prior"]
sub["experience"] = pd.cut(sub["contractor_prior_permits"], bins=bins, labels=labels)
g = sub.groupby("experience", observed=False)["needs_corrections"].agg(["mean", "size"])

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(g.index.astype(str), g["mean"] * 100, color=BLUE)
ax.axhline(df["needs_corrections"].mean() * 100, color=GREY, ls="--", lw=1, label="All permits")
for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
    if n > 0:
        ax.text(i, m * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("% needing repeat corrections"); ax.legend(frameon=False, loc="lower right")
ax.set_title("Repeat-correction rate by contractor's prior permits (permits with a named contractor)")
plt.tight_layout(); plt.show()


cyc = target.loc[keep, ["n_cycles", "city_days"]].copy()
cyc = cyc[cyc["n_cycles"] >= 1]
cyc["cycles"] = cyc["n_cycles"].clip(upper=6).astype(int).astype(str).replace({"6": "6+"})
any_corr_rate = float((cyc["n_cycles"] >= 2).mean())
share = cyc["cycles"].value_counts(normalize=True).sort_index()
days = cyc[cyc["city_days"] >= 0].groupby("cycles")["city_days"].median().reindex(share.index)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
colors = [BLUE if int(c[0]) < MIN_REVIEW_CYCLES else ORANGE for c in share.index]
axes[0].bar(share.index, share.values * 100, color=colors)
axes[0].set_title("Review cycles per permit")
axes[0].set_xlabel("Review cycles (orange = target: repeat corrections)"); axes[0].set_ylabel("% of permits")
for i, v in enumerate(share.values):
    axes[0].text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
axes[1].plot(days.index, days.values, color=ORANGE, marker="o")
axes[1].set_title("Each extra cycle adds weeks of city review")
axes[1].set_xlabel("Review cycles"); axes[1].set_ylabel("Median days under city control")
for i, v in enumerate(days.values):
    axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); plt.show()
print(f"{any_corr_rate:.1%} of permits needed at least one round of corrections (2+ cycles).")
print(f"{(cyc['n_cycles'] >= MIN_REVIEW_CYCLES).mean():.1%} needed {MIN_REVIEW_CYCLES}+ cycles: this is the target.")
print("Median city review days by cycles: " + ", ".join(f"{k}: {v:.0f}" for k, v in days.items()))


rate = df["needs_corrections"].mean()
print(f"Share of permits needing repeat corrections ({MIN_REVIEW_CYCLES}+ review cycles): {rate:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
counts = df["needs_corrections"].map({0: "Approved first cycle", 1: "Needed corrections"}).value_counts()
axes[0].bar(counts.index, counts.values, color=[BLUE if "Approved" in i else ORANGE for i in counts.index])
axes[0].set_title("Target balance")
axes[0].set_ylabel("Permits")
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v:,}\n({v/counts.sum():.0%})", ha="center", va="bottom", fontsize=9)

trend = df.groupby(df["applieddate"].dt.to_period("Q"))["needs_corrections"].mean()
axes[1].plot(trend.index.to_timestamp(), trend.values * 100, color=BLUE, marker="o", ms=3)
axes[1].set_title("Repeat-correction rate by application quarter")
axes[1].set_ylabel("% needing repeat corrections")
plt.tight_layout(); plt.show()


def rate_chart(col, ax, title, top=8, min_n=50):
    g = df.groupby(col)["needs_corrections"].agg(["mean", "size"])
    g = g[g["size"] >= min_n].sort_values("size", ascending=False).head(top).sort_values("mean")
    ax.barh([str(i)[:32] for i in g.index], g["mean"] * 100, color=BLUE)
    ax.axvline(rate * 100, color=GREY, ls="--", lw=1)
    ax.set_title(title); ax.set_xlabel("% needing repeat corrections")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
rate_chart("permitclass", axes[0, 0], "By permit class")
rate_chart("permittypedesc", axes[0, 1], "By permit type")
rate_chart("housingcategory", axes[1, 0], "By housing category")
if df["complexity"].notna().any():
    rate_chart("complexity", axes[1, 1], "By review complexity")
else:
    rate_chart("dwellingunittype", axes[1, 1], "By dwelling unit type")
plt.suptitle("Repeat-correction rate by project type (dashed line = overall rate)", y=1.01, fontweight="bold")
plt.tight_layout(); plt.show()


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Number of review teams at intake (needs the Plan Review data)
g = df.groupby("n_review_types")["needs_corrections"].agg(["mean", "size"])
g = g[g["size"] >= 30]
if PERMITS_ONLY:
    g = df.groupby(df["housingunitsadded"].clip(upper=10).fillna(-1).astype(int))["needs_corrections"].agg(["mean", "size"])
    g = g[(g["size"] >= 30) & (g.index >= 0)]
    g.index = [("10+" if i == 10 else str(i)) for i in g.index]
axes[0].bar(g.index.astype(str), g["mean"] * 100, color=BLUE)
axes[0].set_title("Housing units added" if PERMITS_ONLY else "More review teams, more repeat corrections?")
axes[0].set_xlabel("Housing units added" if PERMITS_ONLY else "Number of review teams in cycle 1"); axes[0].set_ylabel("% needing repeat corrections")

# Project cost deciles
sub = df[df["estprojectcost"].notna()].copy()
sub["cost_decile"] = pd.qcut(sub["estprojectcost"], 10, labels=False, duplicates="drop") + 1
g2 = sub.groupby("cost_decile")["needs_corrections"].mean()
axes[1].plot(g2.index, g2.values * 100, color=ORANGE, marker="o")
axes[1].set_title("Repeat-correction rate by project cost decile")
axes[1].set_xlabel("Cost decile (1 = cheapest 10%)"); axes[1].set_ylabel("% needing repeat corrections")
plt.tight_layout(); plt.show()


# Where the risk is: correction rate on a map grid
geo = df.dropna(subset=["latitude", "longitude"])
geo = geo[(geo["latitude"].between(47.48, 47.74)) & (geo["longitude"].between(-122.44, -122.22))]
fig, ax = plt.subplots(figsize=(6, 7))
hb = ax.hexbin(geo["longitude"], geo["latitude"], C=geo["needs_corrections"] * 100,
               reduce_C_function=np.mean, gridsize=35, mincnt=10, cmap="YlOrBr")
plt.colorbar(hb, ax=ax, label="% needing repeat corrections")
ax.set_title("Repeat-correction rate across Seattle\n(hexagons with 10+ permits)")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()


numeric_features = ["housingunitsadded", "housingunitsremoved", "n_review_types", "log_cost", "cost_missing",
                    "backlog_30d", "applied_year", "applied_month", "latitude", "longitude",
                    "has_related_landuse", "has_contractor", "is_green_building", "has_priority",
                    "standard_dadu_plan", "contractor_prior_permits", "contractor_prior_corr_rate",
                    "contractor_repeat"] + list(routing.columns)
categorical_features = ["permitclass", "permitclassmapped", "permittypemapped", "permittypedesc",
                        "housingcategory", "zoning", "dwellingunittype", "complexity", "originalzip"]
numeric_features = [c for c in numeric_features if c in df.columns]
categorical_features = [c for c in categorical_features if c in df.columns]

X = df[numeric_features + categorical_features].copy()
for c in categorical_features:
    X[c] = X[c].astype("object").where(X[c].notna(), "Unknown").astype(str)
y = df["needs_corrections"]

X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.50, stratify=y, random_state=RANDOM_STATE)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_rest, y_rest, test_size=0.40, stratify=y_rest, random_state=RANDOM_STATE)
print(f"Training:   {len(X_train):,} permits ({y_train.mean():.1%} need repeat corrections)")
print(f"Validation: {len(X_valid):,} permits ({y_valid.mean():.1%} need repeat corrections)")
print(f"Test:       {len(X_test):,} permits ({y_test.mean():.1%} need repeat corrections)")
print(f"Predictors: {len(numeric_features)} numeric + {len(categorical_features)} categorical")


def make_preprocessor(scale, dense=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=15, sparse_output=not dense),
         categorical_features),
    ])

# Tune the tree depth on validation data (a key data mining step)
depths = range(2, 16)
tree_scores = []
for dpt in depths:
    m = Pipeline([("prep", make_preprocessor(False)),
                  ("model", DecisionTreeClassifier(max_depth=dpt, min_samples_leaf=50, random_state=RANDOM_STATE))])
    m.fit(X_train, y_train)
    tree_scores.append((dpt, roc_auc_score(y_train, m.predict_proba(X_train)[:, 1]),
                        roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1])))
ts = pd.DataFrame(tree_scores, columns=["depth", "train_auc", "valid_auc"])
best_depth = int(ts.loc[ts["valid_auc"].idxmax(), "depth"])

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ts["depth"], ts["train_auc"], color=GREY, marker="o", label="Training")
ax.plot(ts["depth"], ts["valid_auc"], color=BLUE, marker="o", label="Validation")
ax.axvline(best_depth, color=ORANGE, ls="--", lw=1)
ax.set_xlabel("Tree depth"); ax.set_ylabel("AUC"); ax.legend(frameon=False)
ax.set_title(f"Choosing tree depth: validation AUC peaks at depth {best_depth}")
plt.tight_layout(); plt.show()
print(f"Tree depth chosen on validation AUC: {best_depth}")

# Gradient boosting: a small grid, chosen on validation AUC
hgb_grid = []
for lr_ in [0.05, 0.1]:
    for leaves in [15, 31]:
        m = Pipeline([("prep", make_preprocessor(False, dense=True)),
                      ("model", HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=300,
                                                               min_samples_leaf=20, random_state=RANDOM_STATE))])
        m.fit(X_train, y_train)
        hgb_grid.append((lr_, leaves, roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1])))
hgb_grid = pd.DataFrame(hgb_grid, columns=["learning_rate", "max_leaf_nodes", "valid_auc"])
best_hgb = hgb_grid.loc[hgb_grid["valid_auc"].idxmax()]
print("Gradient boosting settings chosen on validation AUC:", dict(best_hgb.round(4)))
hgb_grid.round(4)


models = {
    "Baseline (majority)": Pipeline([("prep", make_preprocessor(False)),
                                     ("model", DummyClassifier(strategy="most_frequent"))]),
    "Logistic regression": Pipeline([("prep", make_preprocessor(True)),
                                     ("model", LogisticRegression(max_iter=3000))]),
    "Classification tree": Pipeline([("prep", make_preprocessor(False)),
                                     ("model", DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50,
                                                                      random_state=RANDOM_STATE))]),
    "Random forest": Pipeline([("prep", make_preprocessor(False)),
                               ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                n_jobs=-1, random_state=RANDOM_STATE))]),
    "Gradient boosting": Pipeline([("prep", make_preprocessor(False, dense=True)),
                                   ("model", HistGradientBoostingClassifier(
                                       learning_rate=float(best_hgb["learning_rate"]),
                                       max_leaf_nodes=int(best_hgb["max_leaf_nodes"]), max_iter=300,
                                       min_samples_leaf=20, random_state=RANDOM_STATE))]),
}
REAL_MODELS = ["Logistic regression", "Classification tree", "Random forest", "Gradient boosting"]

def scores(y_true, p, cut=0.5):
    pred = (p >= cut).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "AUC": roc_auc_score(y_true, p) if len(np.unique(p)) > 1 else 0.5}

rows_v, rows_t, probs, probs_valid = [], [], {}, {}
for name, m in models.items():
    m.fit(X_train, y_train)
    probs_valid[name] = m.predict_proba(X_valid)[:, 1]
    probs[name] = m.predict_proba(X_test)[:, 1]          # test-set probabilities, used for everything below
    rows_v.append({"Model": name, **scores(y_valid, probs_valid[name])})
    rows_t.append({"Model": name, **scores(y_test, probs[name])})
results_valid = pd.DataFrame(rows_v).set_index("Model")
results = pd.DataFrame(rows_t).set_index("Model")          # TEST results: these go on the slides
best_name = results_valid.loc[REAL_MODELS, "AUC"].idxmax()  # chosen on validation, not test
print(f"Best model on validation AUC: {best_name}")
print("\nValidation (used for model choice):")
print(results_valid.round(3).to_string())
print("\nTest (reported):")
results.round(3)


# ---- How sure are we? 95% bootstrap intervals for each AUC, and paired differences ----
N_BOOT = 1000
rng = np.random.default_rng(RANDOM_STATE)
yt = np.asarray(y_test)
boot_auc = {n: [] for n in REAL_MODELS}
for _ in range(N_BOOT):
    idx = rng.integers(0, len(yt), len(yt))
    if yt[idx].min() == yt[idx].max():
        continue
    for n in REAL_MODELS:
        boot_auc[n].append(roc_auc_score(yt[idx], probs[n][idx]))
boot_auc = pd.DataFrame(boot_auc)
ci = pd.DataFrame({"AUC": results.loc[REAL_MODELS, "AUC"],
                   "95% low": boot_auc.quantile(0.025), "95% high": boot_auc.quantile(0.975)})
pairs = [(a, "Logistic regression") for a in ["Random forest", "Gradient boosting", "Classification tree"]] + \
        [("Gradient boosting", "Random forest")]
diff_rows = []
for a, b in pairs:
    d = boot_auc[a] - boot_auc[b]
    diff_rows.append({"Comparison": f"{a} minus {b}", "AUC difference": results.loc[a, "AUC"] - results.loc[b, "AUC"],
                      "95% low": d.quantile(0.025), "95% high": d.quantile(0.975),
                      "Clearly different?": "yes" if (d.quantile(0.025) > 0 or d.quantile(0.975) < 0) else "no"})
auc_diffs = pd.DataFrame(diff_rows).set_index("Comparison")
print("Test AUC with 95% bootstrap intervals:")
print(ci.round(3).to_string())
print()
auc_diffs.round(4)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Metric comparison
plot_metrics = results[["Accuracy", "Recall", "AUC"]]
x = np.arange(len(plot_metrics))
w = 0.26
for i, (col, colr) in enumerate(zip(plot_metrics.columns, [GREY, ORANGE, BLUE, "#6B8E23"])):
    axes[0].bar(x + (i - 1) * w, plot_metrics[col], w, label=col, color=colr)
axes[0].set_xticks(x); axes[0].set_xticklabels([n.replace(" (", "\n(") for n in plot_metrics.index], fontsize=8)
axes[0].set_ylim(0, 1); axes[0].legend(frameon=False, ncol=3, loc="upper left")
axes[0].set_title("Test performance")

# ROC curves
for name, colr in zip(REAL_MODELS, [GREY, ORANGE, BLUE, "#6B8E23"]):
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    axes[1].plot(fpr, tpr, color=colr, label=f"{name} (AUC {results.loc[name, 'AUC']:.2f})")
axes[1].plot([0, 1], [0, 1], color="black", ls=":", lw=1, label="Random guess")
axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
axes[1].set_title("ROC curves"); axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()


fig, axes = plt.subplots(1, 4, figsize=(17, 4))
for ax, name in zip(axes, REAL_MODELS):
    cm = confusion_matrix(y_test, (probs[name] >= 0.5).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["0-1 rounds", "Repeat"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title(name)
plt.tight_layout(); plt.show()



def gains(y_true, p):
    order = np.argsort(-p)
    y_sorted = np.asarray(y_true)[order]
    cum = np.cumsum(y_sorted) / y_sorted.sum()
    pct = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    return pct, cum

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, colr in zip(REAL_MODELS, [GREY, ORANGE, BLUE, "#6B8E23"]):
    pct, cum = gains(y_test, probs[name])
    axes[0].plot(pct * 100, cum * 100, color=colr, label=name)
axes[0].plot([0, 100], [0, 100], color="black", ls=":", lw=1, label="Random order")
axes[0].set_xlabel("% of applications screened (highest risk first)")
axes[0].set_ylabel("% of repeat-correction cases caught")
axes[0].set_title("Cumulative gains"); axes[0].legend(frameon=False, fontsize=8)

# Decile lift for the best model
order = np.argsort(-probs[best_name])
dec = pd.DataFrame({"y": np.asarray(y_test)[order]})
dec["decile"] = np.arange(len(dec)) * 10 // len(dec) + 1
lift = dec.groupby("decile")["y"].mean() / y_test.mean()
axes[1].bar(lift.index, lift.values, color=BLUE)
axes[1].axhline(1, color="black", ls=":", lw=1)
axes[1].set_xlabel("Risk decile (1 = riskiest 10%)"); axes[1].set_ylabel("Lift vs. average")
axes[1].set_title(f"Decile lift: {best_name}")
plt.tight_layout(); plt.show()

pct, cum = gains(y_test, probs[best_name])
caught_20 = cum[int(0.2 * len(cum)) - 1]
caught_40 = cum[int(0.4 * len(cum)) - 1]
print(f"{best_name}: screening the riskiest 20% catches {caught_20:.0%} of repeat-correction cases "
      f"({caught_20/0.2:.1f}x random); the riskiest 40% catches {caught_40:.0%}.")

# Precision and recall if SDCI screens a fixed share of applications (a capacity cut-off, not 0.5)
def at_capacity(y_true, p, share):
    y_true = np.asarray(y_true)
    k = int(round(share * len(p)))
    flagged = np.zeros(len(p), dtype=bool)
    flagged[np.argsort(-p)[:k]] = True
    tp = int((flagged & (y_true == 1)).sum())
    return {"Screened": f"top {share:.0%}", "Flagged": k, "Precision": tp / k, "Recall (cases caught)": tp / y_true.sum(),
            "Lift": (tp / k) / y_true.mean()}
capacity = pd.DataFrame([at_capacity(y_test, probs[best_name], s_) for s_ in (0.1, 0.2, 0.3, 0.4)]).set_index("Screened")
prec_20 = capacity.loc["top 20%", "Precision"]
print(f"{best_name}, riskiest 20% screened: {prec_20:.0%} of flagged permits really needed repeat corrections "
      f"(base rate {y_test.mean():.0%}).")
capacity.round(3)


# ---- Are the predicted probabilities honest? Calibration on the test set ----
fig, ax = plt.subplots(figsize=(6, 5))
brier = {}
for name, colr in zip(REAL_MODELS, [GREY, ORANGE, BLUE, "#6B8E23"]):
    frac_pos, mean_pred = calibration_curve(y_test, probs[name], n_bins=10, strategy="quantile")
    ax.plot(mean_pred * 100, frac_pos * 100, marker="o", ms=3, color=colr, label=name)
    brier[name] = brier_score_loss(y_test, probs[name])
ax.plot([0, 100], [0, 100], color="black", ls=":", lw=1, label="Perfect calibration")
ax.set_xlabel("Predicted chance of repeat corrections (%)"); ax.set_ylabel("Actual share (%)")
ax.set_title("Calibration on test permits"); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
brier_base = brier_score_loss(y_test, np.full(len(y_test), y_train.mean()))
print(f"Brier score (lower is better; always guessing the base rate = {brier_base:.3f}):")
pd.Series(brier).round(4)


def feature_names(pipe):
    return pipe.named_steps["prep"].get_feature_names_out()

# Permutation importance on the test set, for the model chosen on validation
perm = permutation_importance(models[best_name], X_test, y_test, scoring="roc_auc", n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=-1)
imp_orig = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False).head(12)

# Logistic regression: biggest odds ratios (numeric features are standardized)
lr = models["Logistic regression"]
coefs = pd.Series(lr.named_steps["model"].coef_[0], index=[n.split("__", 1)[1] for n in feature_names(lr)])
odds = np.exp(coefs).sort_values()
top_odds = pd.concat([odds.head(6), odds.tail(6)])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
imp_orig.sort_values().plot.barh(ax=axes[0], color=BLUE)
axes[0].set_title(f"{best_name}: permutation importance (test)"); axes[0].set_xlabel("Drop in AUC when shuffled")
axes[1].barh([s[:38] for s in top_odds.index], top_odds.values,
             color=[ORANGE if v > 1 else BLUE for v in top_odds.values])
axes[1].axvline(1, color="black", lw=1)
axes[1].set_xscale("log")
axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_title("Logistic regression: odds ratios\n(>1 raises repeat-correction risk, <1 lowers it)")
plt.tight_layout(); plt.show()
imp_orig.round(4)


# A readable 3-level tree for the slides (the full tuned tree is too big to show)
small = Pipeline([("prep", make_preprocessor(False)),
                  ("model", DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=RANDOM_STATE))])
small.fit(X_train, y_train)
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(small.named_steps["model"], feature_names=[n.split("__", 1)[1] for n in feature_names(small)],
          class_names=["0-1 rounds", "Repeat"], filled=True, rounded=True, impurity=False,
          proportion=True, fontsize=8, ax=ax)
ax.set_title("Intake rules: three-level classification tree", fontweight="bold")
plt.tight_layout(); plt.show()


def make_prep(num_cols, cat_cols, scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=15), cat_cols),
    ])

contractor_feats = ["contractor_prior_permits", "contractor_prior_corr_rate", "contractor_repeat"]
num_no_contractor = [c for c in numeric_features if c not in contractor_feats]

ablation = []
for name, est, scale in [("Logistic regression", LogisticRegression(max_iter=3000), True),
                         ("Random forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                  n_jobs=-1, random_state=RANDOM_STATE), False)]:
    m = Pipeline([("prep", make_prep(num_no_contractor, categorical_features, scale)), ("model", est)])
    m.fit(X_train, y_train)
    auc_without = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    ablation.append({"Model": name, "Without contractor history": auc_without,
                     "With contractor history": results.loc[name, "AUC"]})
ablation = pd.DataFrame(ablation).set_index("Model")
ablation["AUC gain"] = ablation["With contractor history"] - ablation["Without contractor history"]

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(ablation))
ax.bar(x - 0.18, ablation["Without contractor history"], 0.36, color=GREY, label="Without contractor history")
ax.bar(x + 0.18, ablation["With contractor history"], 0.36, color=BLUE, label="With contractor history")
ax.set_xticks(x); ax.set_xticklabels(ablation.index)
lo = ablation[["Without contractor history", "With contractor history"]].values.min()
ax.set_ylim(max(0.5, lo - 0.05), min(1, ablation.values[:, :2].max() + 0.03))
ax.set_ylabel("Test AUC"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Value of contractor history")
plt.tight_layout(); plt.show()
ablation.round(4)


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df["city_days"] = target["city_days"].reindex(df["permitnum"]).values
n_neg = int((df["city_days"] < 0).sum())
reg_ok = df["city_days"].notna() & (df["city_days"] >= 0)
day_cap = df.loc[reg_ok, "city_days"].quantile(0.99)
y_days = df["city_days"].clip(upper=day_cap)

tr_idx = X_train.index[reg_ok.loc[X_train.index]]
va_idx = X_valid.index[reg_ok.loc[X_valid.index]]
te_idx = X_test.index[reg_ok.loc[X_test.index]]
Xr_train, Xr_valid, Xr_test = X.loc[tr_idx], X.loc[va_idx], X.loc[te_idx]
yr_train, yr_valid, yr_test = y_days.loc[tr_idx], y_days.loc[va_idx], y_days.loc[te_idx]
print(f"Dropped {n_neg:,} permits with negative day counts; capped at {day_cap:,.0f} days.")
print(f"Regression training: {len(tr_idx):,} | validation: {len(va_idx):,} | test: {len(te_idx):,} permits")
print(f"Median city review time: {y_days[reg_ok].median():.0f} days (mean {y_days[reg_ok].mean():.0f})")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hist(y_days[reg_ok], bins=60, color=BLUE)
ax.axvline(y_days[reg_ok].median(), color=ORANGE, ls="--", label=f"Median {y_days[reg_ok].median():.0f} days")
ax.set_xlabel("Days under city control"); ax.set_ylabel("Permits"); ax.legend(frameon=False)
ax.set_title("Plan review time is right-skewed: most permits are quick, a long tail is not")
plt.tight_layout(); plt.show()


# Tune regression tree depth on validation MAE
reg_depth_scores = []
for dpt in range(2, 16):
    m = Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                  ("model", DecisionTreeRegressor(max_depth=dpt, min_samples_leaf=50, random_state=RANDOM_STATE))])
    m.fit(Xr_train, yr_train)
    reg_depth_scores.append((dpt, mean_absolute_error(yr_valid, m.predict(Xr_valid))))
best_reg_depth = min(reg_depth_scores, key=lambda t: t[1])[0]

reg_models = {
    "Baseline (average)": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                                    ("model", DummyRegressor(strategy="mean"))]),
    "Linear regression (log days)": TransformedTargetRegressor(
        regressor=Pipeline([("prep", make_prep(numeric_features, categorical_features, True)),
                            ("model", LinearRegression())]),
        func=np.log1p, inverse_func=np.expm1),
    "Regression tree": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                                 ("model", DecisionTreeRegressor(max_depth=best_reg_depth, min_samples_leaf=50,
                                                                 random_state=RANDOM_STATE))]),
    "Random forest": Pipeline([("prep", make_prep(numeric_features, categorical_features, False)),
                               ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=20,
                                                               n_jobs=-1, random_state=RANDOM_STATE))]),
}

reg_rows, reg_preds = [], {}
for name, m in reg_models.items():
    m.fit(Xr_train, yr_train)
    pv = np.clip(m.predict(Xr_valid), 0, None)
    p = np.clip(m.predict(Xr_test), 0, None)
    reg_preds[name] = p
    reg_rows.append({
        "Model": name,
        "Valid MAE": mean_absolute_error(yr_valid, pv),
        "MAE (days)": mean_absolute_error(yr_test, p),
        "RMSE (days)": np.sqrt(mean_squared_error(yr_test, p)),
        "R2": r2_score(yr_test, p),
        "Within 30 days": np.mean(np.abs(yr_test - p) <= 30),
    })
reg_results = pd.DataFrame(reg_rows).set_index("Model")
best_reg = reg_results.drop("Baseline (average)")["Valid MAE"].idxmin()   # chosen on validation
print(f"Regression tree depth chosen on validation MAE: {best_reg_depth}; best model on validation: {best_reg}")
print("Test results (reported):")
reg_results.round(3)


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].barh(reg_results.index, reg_results["MAE (days)"],
             color=[GREY if "Baseline" in n else (ORANGE if n == best_reg else BLUE) for n in reg_results.index])
axes[0].invert_yaxis()
axes[0].set_xlabel("Mean absolute error (days, lower is better)")
axes[0].set_title("Test error by model")

samp = np.random.default_rng(RANDOM_STATE).choice(len(yr_test), size=min(3000, len(yr_test)), replace=False)
axes[1].scatter(yr_test.values[samp], reg_preds[best_reg][samp], s=6, alpha=0.35, color=BLUE)
lim = [0, day_cap]
axes[1].plot(lim, lim, color="black", ls=":", lw=1)
axes[1].set_xlabel("Actual days"); axes[1].set_ylabel("Predicted days")
axes[1].set_title(f"{best_reg}: predicted vs. actual")

rf_r = reg_models["Random forest"]
imp_r = pd.Series(rf_r.named_steps["model"].feature_importances_, index=rf_r.named_steps["prep"].get_feature_names_out())
base_r = {}
for n, v in imp_r.items():
    raw = n.split("__", 1)[1]
    orig = next((c for c in categorical_features if raw.startswith(c + "_")), raw)
    base_r[orig] = base_r.get(orig, 0) + v
imp_r_orig = pd.Series(base_r).sort_values(ascending=False).head(10)
imp_r_orig.sort_values().plot.barh(ax=axes[2], color=BLUE)
axes[2].set_title("Random forest: drivers of review time"); axes[2].set_xlabel("Importance")
plt.tight_layout(); plt.show()


time_split_date = df["applieddate"].max() - pd.Timedelta(days=365)
is_test = (df["applieddate"] > time_split_date).values
Xt_train, Xt_test = X[~is_test], X[is_test]
yt_train, yt_test = y[~is_test], y[is_test]
print(f"Train: applications before {time_split_date.date()} ({len(Xt_train):,} permits, "
      f"{yt_train.mean():.1%} need repeat corrections)")
print(f"Test:  applications after  {time_split_date.date()} ({len(Xt_test):,} permits, "
      f"{yt_test.mean():.1%} need repeat corrections)")

def caught_at(y_true, p, share=0.2):
    pct, cum = gains(y_true, p)
    return cum[max(int(share * len(cum)) - 1, 0)]

temporal = []
for name in REAL_MODELS:
    m = clone(models[name])
    m.fit(Xt_train, yt_train)
    p = m.predict_proba(Xt_test)[:, 1]
    temporal.append({
        "Model": name,
        "AUC (random split, test)": results.loc[name, "AUC"],
        "AUC (train past, test newest year)": roc_auc_score(yt_test, p),
        "Caught in top 20% (random split, test)": caught_at(y_test, probs[name]),
        "Caught in top 20% (newest year)": caught_at(yt_test, p),
    })
temporal = pd.DataFrame(temporal).set_index("Model")

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(temporal))
ax.bar(x - 0.18, temporal["AUC (random split, test)"], 0.36, color=GREY, label="Random split")
ax.bar(x + 0.18, temporal["AUC (train past, test newest year)"], 0.36, color=BLUE, label="Train on past, test newest year")
ax.set_xticks(x); ax.set_xticklabels(temporal.index)
ax.set_ylim(0.5, 1); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Random split vs. realistic time-based test")
plt.tight_layout(); plt.show()
temporal.round(3)


cohorts = []
for start in pd.date_range("2018-12-01", time_split_date + pd.Timedelta(days=1), freq="12MS"):
    end = start + pd.DateOffset(years=1)
    t = target[(target["applieddate"] >= start) & (target["applieddate"] < end) & target["review_done"]]
    t_cens = t[t["review_complete_date"] <= end + pd.Timedelta(days=365)]
    cohorts.append({"Applied": f"{start:%b %Y} - {(end - pd.Timedelta(days=1)):%b %Y}",
                    "Permits finished by data end": len(t), "Rate (all finished)": t["needs_corrections"].mean(),
                    "Rate (finished within 12 months, like newest)": t_cens["needs_corrections"].mean()})
cohorts = pd.DataFrame(cohorts).set_index("Applied")
cohorts["Censoring effect (pts)"] = (cohorts["Rate (finished within 12 months, like newest)"] - cohorts["Rate (all finished)"]) * 100
older = cohorts.iloc[:-1]
print(f"Censoring lowers older cohorts' rates by {-older['Censoring effect (pts)'].mean():.1f} points on average; "
      f"the newest cohort sits {(older['Rate (finished within 12 months, like newest)'].iloc[-3:].mean() - cohorts['Rate (all finished)'].iloc[-1]) * 100:.1f} "
      f"points below the three previous cohorts under the same rule.")
cohorts.round(3)


# ---- Business value of screening the riskiest 20% ----
yrs = sorted(rv["applieddate"].dt.year.dropna().unique())
full_years = [y_ for y_ in yrs if pd.Timestamp(f"{int(y_)}-12-31") <= cutoff][-3:]
per_year = rv.groupby("permitnum")["applieddate"].min().dt.year.value_counts().reindex(full_years)
annual = float(per_year.mean())

tot = rv[rv["permitnum"].isin(keep)].groupby("permitnum").agg(cyc=("numberreviewcycles", "max"), total=("totaldaysplanreview", "max"))
med_total = tot[tot["total"] >= 0].groupby(tot["cyc"].clip(upper=6))["total"].median()
days_per_cycle = float(med_total.loc[3] - med_total.loc[2])

SCREEN, EFFECTS, COST_OF_CAPITAL = 0.20, [0.20, 0.35, 0.50], 0.07
prec_model, prec_random = float(prec_20), float(y_test.mean())
flag_mask = np.zeros(len(y_test), dtype=bool); flag_mask[np.argsort(-probs[best_name])[:int(round(SCREEN * len(y_test)))]] = True
median_value_flagged = float(df.loc[X_test.index[flag_mask], "estprojectcost"].median())
cost_per_day = median_value_flagged * COST_OF_CAPITAL / 365

screened = annual * SCREEN
rows_b = []
for e in EFFECTS:
    for label, prec in [("Model picks the 20%", prec_model), ("Random 20%", prec_random)]:
        cyc_saved = screened * prec * e
        rows_b.append({"Check removes a cycle for": f"{e:.0%} of repeat permits", "Targeting": label,
                       "Permits checked / yr": round(screened), "Repeat-correction permits reached / yr": round(screened * prec),
                       "Review cycles avoided / yr": round(cyc_saved), "Permit-days of delay avoided / yr": round(cyc_saved * days_per_cycle),
                       "Illustrative carrying cost avoided / yr": round(cyc_saved * days_per_cycle * cost_per_day, -3)})
business = pd.DataFrame(rows_b)
base_case = business[(business["Check removes a cycle for"] == "35% of repeat permits") & (business["Targeting"] == "Model picks the 20%")].iloc[0]
base_random = business[(business["Check removes a cycle for"] == "35% of repeat permits") & (business["Targeting"] == "Random 20%")].iloc[0]
print(f"Permits entering plan review per year: {annual:,.0f} (applied {int(full_years[0])}-{int(full_years[-1])}).")
print(f"Median total plan-review days: 2 cycles {med_total.loc[2]:.0f}, 3 cycles {med_total.loc[3]:.0f} -> one extra cycle adds {days_per_cycle:.0f} days.")
print(f"Median estimated value of the flagged projects: ${median_value_flagged:,.0f} -> about ${cost_per_day:,.0f} per day at {COST_OF_CAPITAL:.0%}.")
print(f"Base case (35% effect): {base_case['Review cycles avoided / yr']:,} review cycles and {base_case['Permit-days of delay avoided / yr']:,} permit-days a year, "
      f"vs {base_random['Review cycles avoided / yr']:,} cycles if the same staff time went to a random 20% ({prec_model / prec_random:.1f}x).")
business


b = results.loc["Baseline (majority)"]
best = results.loc[best_name]
rb = reg_results.loc["Baseline (average)"]
rbest = reg_results.loc[best_reg]
print("RESULTS SUMMARY (all model numbers are on the TEST set unless noted)")
print("-" * 78)
print(f"Data: {review_raw.shape[0]:,} {'permit' if PERMITS_ONLY else 'review-task'} records rolled up to {len(df):,} permits "
      f"(applied 2018 to {cutoff.date()}, data frozen at {DATA_END.date()}), {len(numeric_features) + len(categorical_features)} predictors.")
print(f"Split: {len(X_train):,} training / {len(X_valid):,} validation / {len(X_test):,} test permits.")
print()
print("MODEL 1: Will the permit need repeat corrections? (classification)")
print(f"  {any_corr_rate:.1%} of permits needed at least one round of corrections; "
      f"{rate:.1%} needed {MIN_REVIEW_CYCLES} or more review cycles (the target).")
print(f"  Baseline accuracy (always guess '{'repeat' if rate >= 0.5 else 'not repeat'}'): {b['Accuracy']:.1%}.")
for n in REAL_MODELS:
    print(f"  {n:20s} AUC {results.loc[n, 'AUC']:.3f}  (95% CI {ci.loc[n, '95% low']:.3f}-{ci.loc[n, '95% high']:.3f}), "
          f"accuracy {results.loc[n, 'Accuracy']:.1%}")
print(f"  Model chosen on validation: {best_name}.")
for c_, r_ in auc_diffs.iterrows():
    print(f"  {c_}: {r_['AUC difference']:+.4f} (95% CI {r_['95% low']:+.4f} to {r_['95% high']:+.4f}) -> clearly different: {r_['Clearly different?']}")
print(f"  Screening the riskiest 20%: catches {capacity.loc['top 20%', 'Recall (cases caught)']:.0%} of repeat cases; "
      f"precision {prec_20:.0%} ({capacity.loc['top 20%', 'Lift']:.2f}x the base rate).")
print(f"  Brier score: " + ", ".join(f"{k} {v:.3f}" for k, v in brier.items()) + f" (base rate guess {brier_base:.3f}).")
print(f"  Top drivers (permutation importance): {', '.join(imp_orig.index[:5])}.")
print()
print("CONTRACTOR HISTORY (test AUC)")
for name, r in ablation.iterrows():
    print(f"  {name}: {r['Without contractor history']:.4f} without -> {r['With contractor history']:.4f} with "
          f"({r['AUC gain']:+.4f}).")
print()
print("MODEL 2: How many days will city review take? (regression, test set)")
print(f"  Median review time: {y_days[reg_ok].median():.0f} days under city control.")
print(f"  Baseline (always predict the average): MAE {rb['MAE (days)']:.1f} days.")
for n, r in reg_results.iterrows():
    print(f"  {n:30s} MAE {r['MAE (days)']:.1f}  RMSE {r['RMSE (days)']:.1f}  R2 {r['R2']:.2f}  within 30 days {r['Within 30 days']:.0%}")
print(f"  Chosen on validation: {best_reg}.")
print()
print("TEMPORAL VALIDATION (train on past, test on newest 12 months)")
for name, r in temporal.iterrows():
    print(f"  {name}: AUC {r['AUC (random split, test)']:.3f} random split -> "
          f"{r['AUC (train past, test newest year)']:.3f} on the newest year; top 20% catches {r['Caught in top 20% (newest year)']:.0%}.")
print(f"  Repeat rate: {yt_train.mean():.1%} in training years vs {yt_test.mean():.1%} in the newest year.")
print()
print("BUSINESS VALUE (screen the riskiest 20%; check removes a cycle for 35% of flagged repeat permits)")
print(f"  {annual:,.0f} permits a year; {base_case['Permits checked / yr']:,} checked; {base_case['Repeat-correction permits reached / yr']:,} repeat-correction permits reached "
      f"(random: {base_random['Repeat-correction permits reached / yr']:,}).")
print(f"  {base_case['Review cycles avoided / yr']:,} review cycles and {base_case['Permit-days of delay avoided / yr']:,} permit-days avoided a year "
      f"(one cycle = {days_per_cycle:.0f} days); illustrative carrying cost ${base_case['Illustrative carrying cost avoided / yr']:,.0f}.")
print()
print("DRIFT CHECK (same 12-month censoring applied to every cohort)")
for idx_, r in cohorts.iterrows():
    print(f"  {idx_}: {r['Rate (all finished)']:.1%} all finished, {r['Rate (finished within 12 months, like newest)']:.1%} with newest-year censoring")


import json
from datetime import date

IS_DEMO_DATA = False   # leave False when running on the real Seattle CSVs

WEB_CAT = {"permitclass": 25, "permittypedesc": 25, "housingcategory": 25,
           "zoning": 40, "dwellingunittype": 25, "originalzip": 45}
WEB_NUM = ["log_cost", "cost_missing", "housingunitsadded", "housingunitsremoved", "has_related_landuse",
           "has_contractor", "log_contractor_prior", "contractor_prior_corr_rate", "standard_dadu_plan"]

w = df.copy()
w["log_contractor_prior"] = np.log1p(w["contractor_prior_permits"])
w_tr, w_va, w_te = w.loc[X_train.index], w.loc[X_valid.index], w.loc[X_test.index]

def cat_text(series):
    return series.astype("object").where(series.notna(), "").astype(str).str.strip()

keep_levels = {}
for c, k in WEB_CAT.items():
    vc = cat_text(w_tr[c]).loc[lambda s: s != ""].value_counts()
    keep_levels[c] = list(vc[vc >= 30].head(k).index)

def norm_cat(series, c):
    t = cat_text(series)
    return np.where(t == "", "Unknown", np.where(t.isin(keep_levels[c]), t, "Other"))

num_stats = {}
for c in WEB_NUM:
    med = float(w_tr[c].median()) if w_tr[c].notna().any() else 0.0
    filled = w_tr[c].fillna(med)
    sd = float(filled.std()) or 1.0
    num_stats[c] = {"median": med, "mean": float(filled.mean()), "std": sd}

def design(frame):
    cols, names = [], []
    for c in WEB_NUM:
        st = num_stats[c]
        cols.append(((frame[c].fillna(st["median"]) - st["mean"]) / st["std"]).values)
        names.append(c)
    for c in WEB_CAT:
        v = norm_cat(frame[c], c)
        for lvl in keep_levels[c] + ["Other", "Unknown"]:
            cols.append((v == lvl).astype(float))
            names.append(f"{c}={lvl}")
    return np.column_stack(cols), names

Xw_tr, web_names = design(w_tr)
Xw_va, _ = design(w_va)
Xw_te, _ = design(w_te)
web_lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xw_tr, w_tr["needs_corrections"])
web_auc_valid = roc_auc_score(w_va["needs_corrections"], web_lr.predict_proba(Xw_va)[:, 1])
web_auc = roc_auc_score(w_te["needs_corrections"], web_lr.predict_proba(Xw_te)[:, 1])
print(f"Web model (contractor-known fields only): test AUC {web_auc:.3f} (validation {web_auc_valid:.3f}) "
      f"vs. {results.loc['Logistic regression', 'AUC']:.3f} for the full logistic regression")

# ---- Platt recalibration on the newest year (fit on validation, check on test) ----
z_va, z_te = web_lr.decision_function(Xw_va), web_lr.decision_function(Xw_te)
new_va = (w_va["applieddate"] > time_split_date).values
new_te = (w_te["applieddate"] > time_split_date).values
platt = LogisticRegression(C=1e6, max_iter=1000).fit(z_va[new_va].reshape(-1, 1), w_va["needs_corrections"].values[new_va])
CAL_A, CAL_B = float(platt.intercept_[0]), float(platt.coef_[0][0])
def calibrate(z):
    return 1 / (1 + np.exp(-(CAL_A + CAL_B * z)))
y_new = w_te["needs_corrections"].values[new_te]
p_raw_new, p_cal_new = 1 / (1 + np.exp(-z_te[new_te])), calibrate(z_te[new_te])
recal = pd.DataFrame({"Average predicted": [p_raw_new.mean(), p_cal_new.mean()],
                      "Actual rate": [y_new.mean(), y_new.mean()],
                      "Brier": [brier_score_loss(y_new, p_raw_new), brier_score_loss(y_new, p_cal_new)],
                      "AUC": [roc_auc_score(y_new, p_raw_new), roc_auc_score(y_new, p_cal_new)]},
                     index=["Before recalibration", "After recalibration"])
print(f"Platt scaling: p = sigmoid({CAL_A:.4f} + {CAL_B:.4f} * score), fit on {new_va.sum():,} newest-year validation permits.")
print(f"Checked on {new_te.sum():,} newest-year test permits:")
print(recal.round(4).to_string())
p_va = calibrate(np.concatenate([z_va, z_te]))   # calibrated scores on all held-out permits (for the percentile dots)

coef = dict(zip(web_names, web_lr.coef_[0]))
cat_export = {}
for c in WEB_CAT:
    lv = {lvl: float(coef[f"{c}={lvl}"]) for lvl in keep_levels[c] + ["Other", "Unknown"]}
    shares = pd.Series(norm_cat(w_tr[c], c)).value_counts(normalize=True)
    cat_export[c] = {"levels": lv, "baseline": float(sum(lv[k] * shares.get(k, 0) for k in lv))}
num_export = {c: {**num_stats[c], "coef": float(coef[c])} for c in WEB_NUM}


# ---- Reference data the web page uses to check each field ----
def rate_table(col, min_n=5, top=300):
    t = cat_text(df[col])
    g = df.assign(_v=t).loc[lambda d: d["_v"] != ""].groupby("_v")["needs_corrections"].agg(["mean", "size"])
    g = g[g["size"] >= min_n].sort_values("size", ascending=False).head(top)
    return {k: {"rate": round(float(r["mean"]), 4), "n": int(r["size"])} for k, r in g.iterrows()}

value_lists = {c: rate_table(c) for c in ["permitclass", "permittypedesc", "housingcategory", "zoning", "dwellingunittype"]}
value_lists["originalzip"] = rate_table("originalzip", min_n=10)

def pct(series):
    s = series.dropna()
    return {f"p{q}": round(float(s.quantile(q / 100)), 0) for q in (1, 5, 50, 95, 99)} | {"n": int(len(s))}

cost_ranges = {"_all": pct(df["estprojectcost"])}
for (pc, pt), g in df.groupby([cat_text(df["permitclass"]), cat_text(df["permittypedesc"])]):
    if g["estprojectcost"].notna().sum() >= 30:
        cost_ranges[f"{pc}|{pt}"] = pct(g["estprojectcost"])
for pc, g in df.groupby(cat_text(df["permitclass"])):
    if g["estprojectcost"].notna().sum() >= 30:
        cost_ranges[f"{pc}|"] = pct(g["estprojectcost"])
units_ranges = {pc: pct(g["housingunitsadded"]) for pc, g in df.groupby(cat_text(df["permitclass"]))
                if g["housingunitsadded"].notna().sum() >= 30}

# Which review teams send projects back most often, by permit class (cycle-1 review tasks)
c1x = c1.merge(df[["permitnum"]], on="permitnum").copy()
c1x["pclass"] = cat_text(c1x["permitclass"])
c1x["corr"] = (c1x["reviewresultdesc"].astype(str).str.strip().str.lower() == "corrections required").astype(int)
team_rates = {}
for pc, g in list(c1x.groupby("pclass")) + [("_all", c1x)]:
    t = g.groupby("reviewtype")["corr"].agg(["mean", "size"])
    t = t[t["size"] >= 30].sort_values("mean", ascending=False).head(6)
    if len(t):
        team_rates[pc] = [{"team": str(k), "rate": round(float(r["mean"]), 4), "n": int(r["size"])} for k, r in t.iterrows()]

if PERMITS_ONLY:
    team_rates = {}  # no per-team results without the Plan Review data

# Contractor history as of the end of the data (same smoothing as section 5c)
city_rate_end = float(hist["needs_corrections"].mean())
ch = hist.dropna(subset=["contractor"]).groupby("contractor")["needs_corrections"].agg(["sum", "size"])
ch = ch[ch["size"] >= 2]
contractors = {k: [int(r["size"]), int(r["sum"])] for k, r in ch.iterrows()}

# Format of related land use permit numbers, e.g. 3038227-LU
mup = review_raw["relatedmup"].dropna().astype(str).str.strip()
mup_regex = r"^\d{6,7}-LU$"
mup_match = float(mup.str.match(mup_regex, case=False).mean()) if len(mup) else 0.0

pv = pd.Series(p_va)
model_export = {
    "meta": {
        "generated": str(date.today()), "demo": IS_DEMO_DATA,
        "source": ("City of Seattle open data: Building Permits (76t5-zqzr)" if PERMITS_ONLY else
                   "City of Seattle open data: Plan Review (tqk8-y2z5) and Building Permits (76t5-zqzr)"),
        "min_review_cycles": MIN_REVIEW_CYCLES, "any_correction_rate": round(any_corr_rate, 4),
        "median_city_days_by_cycles": {k: float(v) for k, v in days.items()},
        "permits_trained": int(len(w_tr)), "permits_validated": int(len(w_te)),
        "applied_from": str(df["applieddate"].min().date()), "applied_to": str(df["applieddate"].max().date()),
        "base_rate": round(float(df["needs_corrections"].mean()), 4), "validation_auc": round(float(web_auc), 4),
        "auc_set": "test", "recent_rate": round(float(yt_test.mean()), 4),
        "calibrated_on": f"permits applied after {time_split_date.date()} through {cutoff.date()}",
        "score_percentiles": [round(float(pv.quantile(q / 100)), 4) for q in range(0, 101, 5)],
    },
    "model": {"intercept": float(web_lr.intercept_[0]), "numeric": num_export, "categorical": cat_export,
              "calibration": {"a": CAL_A, "b": CAL_B},
              "cost_cap": float(cap), "smooth_k": SMOOTH_K, "city_rate_end": city_rate_end},
    "reference": {"values": value_lists, "cost_ranges": cost_ranges, "units_ranges": units_ranges,
                  "review_teams": team_rates, "contractors": contractors,
                  "mup_regex": mup_regex if mup_match >= 0.8 else None},
}


# ---- Score a draft exactly the way the web page does, and check it against scikit-learn ----
def draft_features(d):
    m = model_export["model"]
    cost = pd.to_numeric(d.get("EstProjectCost"), errors="coerce")
    cost = np.nan if (pd.isna(cost) or cost <= 0) else min(cost, m["cost_cap"])
    name = str(d.get("ContractorCompanyName") or "").upper().strip()
    n, corr = model_export["reference"]["contractors"].get(name, [0, 0])
    row = {
        "log_cost": np.log10(cost + 1) if not pd.isna(cost) else np.nan,
        "cost_missing": int(pd.isna(cost)),
        "housingunitsadded": pd.to_numeric(d.get("HousingUnitsAdded"), errors="coerce"),
        "housingunitsremoved": pd.to_numeric(d.get("HousingUnitsRemoved"), errors="coerce"),
        "has_related_landuse": int(bool(str(d.get("RelatedMup") or "").strip())),
        "has_contractor": int(bool(name)),
        "log_contractor_prior": np.log1p(n),
        "contractor_prior_corr_rate": (corr + m["smooth_k"] * m["city_rate_end"]) / (n + m["smooth_k"]),
        "standard_dadu_plan": int(str(d.get("StandardPlan") or "").strip().lower() in ("yes", "true", "1", "y")),
    }
    for c, field in [("permitclass", "PermitClass"), ("permittypedesc", "PermitTypeDesc"),
                     ("housingcategory", "HousingCategory"), ("zoning", "Zoning"),
                     ("dwellingunittype", "DwellingUnitType"), ("originalzip", "OriginalZip")]:
        v = str(d.get(field) or "").strip()
        row[c] = v[:5] if c == "originalzip" else v
    return row

def score_draft(d):
    m = model_export["model"]
    f = draft_features(d)
    z = m["intercept"]
    for c, st in m["numeric"].items():
        x = st["median"] if pd.isna(f[c]) else f[c]
        z += st["coef"] * (x - st["mean"]) / st["std"]
    for c, info in m["categorical"].items():
        v = f[c]
        match = next((k for k in info["levels"] if k not in ("Other", "Unknown") and k.lower() == v.lower()), None)
        z += info["levels"][match if match else ("Unknown" if v == "" else "Other")]
    cal = m.get("calibration", {"a": 0.0, "b": 1.0})
    return 1 / (1 + np.exp(-(cal["a"] + cal["b"] * z)))

# Check: rows with no contractor, rebuilt as drafts, must score the same as scikit-learn
chk = w_va[w_va["has_contractor"] == 0].head(200)
drafts = [{"PermitClass": r.permitclass, "PermitTypeDesc": r.permittypedesc, "HousingCategory": r.housingcategory,
           "Zoning": r.zoning, "DwellingUnitType": r.dwellingunittype, "OriginalZip": r.originalzip,
           "EstProjectCost": r.estprojectcost, "HousingUnitsAdded": r.housingunitsadded,
           "HousingUnitsRemoved": r.housingunitsremoved, "RelatedMup": "1234567-LU" if r.has_related_landuse else "",
           "StandardPlan": "yes" if r.standard_dadu_plan else "no", "ContractorCompanyName": ""}
          for r in chk.itertuples()]
drafts = [{k: ("" if (not isinstance(v, str) and pd.isna(v)) else v) for k, v in d.items()} for d in drafts]
mine = np.array([score_draft(d) for d in drafts])
sk = calibrate(web_lr.decision_function(design(chk.assign(contractor_prior_corr_rate=city_rate_end, log_contractor_prior=0.0))[0]))
print(f"Max difference between draft scoring and scikit-learn: {np.abs(mine - sk).max():.2e}")

# Test cases the web page re-checks on load, so a broken model file is caught
model_export["tests"] = [{"draft": d, "p": round(float(score_draft(d)), 6)} for d in drafts[:5]]

with open("permit_model.json", "w") as fh:
    json.dump(model_export, fh, separators=(",", ":"), default=str)
print(f"Wrote permit_model.json ({os.path.getsize('permit_model.json')/1e3:.0f} KB)")
try:
    from google.colab import files
    files.download("permit_model.json")
except ImportError:
    pass
