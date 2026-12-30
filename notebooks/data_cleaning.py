# %% [markdown]
# # Sections 2-4: Data loading, cleaning/validation, integration & feature engineering
# Each `# %%` block is one notebook cell. Paste in order, or open this file in VS Code / Jupytext as a notebook.

# %%
import pandas as pd, numpy as np
import warnings; warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

PATH = "/mnt/user-data/uploads/"          # change to your local data folder
LOYALTY_LAUNCH = pd.Timestamp("2024-06-01")
REPAIR_LAUNCH  = pd.Timestamp("2025-04-01")
DATA_END       = pd.Timestamp("2026-10-31")

# %% [markdown]
# ## 2. Load and inspect

# %%
customers = pd.read_csv(PATH + "customers.csv")
sales     = pd.read_csv(PATH + "sales.csv", low_memory=False)   # tier_at_purchase has mixed NaN/str
items     = pd.read_csv(PATH + "items.csv")

for name, df in [("customers", customers), ("sales", sales), ("items", items)]:
    print(f"\n===== {name}: {df.shape[0]:,} rows x {df.shape[1]} cols =====")
    print(df.dtypes.to_string())
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0].to_string())

# %% [markdown]
# ## 3. Cleaning and validation
# Every fix is logged in `clean_log` so the cleaning is auditable (useful for the methodology slide).

# %%
clean_log = []
def log(step, n, action): clean_log.append({"step": step, "rows_affected": int(n), "action": action})

# ---- 3a. Strip whitespace on all text columns ------------------------------------------
for df in (customers, sales, items):
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

# ---- 3b. Parse dates / times ------------------------------------------------------------
customers["signup_date"]       = pd.to_datetime(customers["signup_date"], errors="coerce")
customers["loyalty_join_date"] = pd.to_datetime(customers["loyalty_join_date"], errors="coerce")
sales["date"]     = pd.to_datetime(sales["date"], errors="coerce")
sales["datetime"] = pd.to_datetime(sales["date"].dt.strftime("%Y-%m-%d") + " " + sales["time"], errors="coerce")
print("Unparseable dates -> customers.signup:", customers.signup_date.isna().sum(),
      "| sales.date:", sales.date.isna().sum(), "| sales.datetime:", sales.datetime.isna().sum())

# ---- 3c. Duplicates ---------------------------------------------------------------------
# Multi-unit buys are stored in `quantity`, so identical full rows are system duplicates.
dups = sales.duplicated(keep="first")
log("sales exact duplicates", dups.sum(), "dropped")
sales = sales.loc[~dups].copy()
assert not customers.customer_id.duplicated().any(), "duplicate customer_id"
assert not items.item_id.duplicated().any(), "duplicate item_id"

# ---- 3d. Categorical standardisation ----------------------------------------------------
# interests stored in inconsistent order ("Yoga;Run" vs "Run;Yoga") -> sort alphabetically
customers["interests"] = customers["interests"].fillna("Unknown").apply(lambda x: ";".join(sorted(x.split(";"))))
for col in ["age_band", "home_area"]:
    n = customers[col].isna().sum(); log(f"customers.{col} missing", n, "filled 'Unknown'")
    customers[col] = customers[col].fillna("Unknown")

valid = {
    "acquisition_channel": {"Walk-in", "Social Media", "Referral", "Pilates Campaign"},
    "age_band": {"18-24", "25-34", "35-44", "45-54", "55+", "Unknown"},
}
for col, ok in valid.items():
    bad = set(customers[col].unique()) - ok
    print(f"{col}: unexpected values -> {bad if bad else 'none'}")
print("row_type values:", sorted(sales.row_type.unique()))
print("tier values   :", sales.tier_at_purchase.dropna().unique().tolist())

# ---- 3e. Referential integrity ----------------------------------------------------------
print("\nSales rows with unknown customer:", (~sales.customer_id.isin(customers.customer_id)).sum())
print("Sales rows with unknown item    :", (~sales.item_id.isin(items.item_id)).sum())
print("Customers with no sales         :", (~customers.customer_id.isin(sales.customer_id)).sum())

# %% [markdown]
# ### 3f. Business-rule validation (flag, don't silently delete)

# %%
def check(label, mask):
    print(f"{label:<75s}{int(mask.sum()):>8,}")
    return mask

it_idx = items.set_index("item_id")
sales["list_price"] = sales.item_id.map(it_idx.price)
sales["unit_cost"]  = sales.item_id.map(it_idx.production_cost)
sales["is_repair_item"] = sales.item_id.isin(["R01", "R02"])

print("---- Data-quality flags ----")
check("Quantity sign wrong (Return must be -1; others > 0)",
      ((sales.row_type == "Return") & (sales.quantity != -1)) | ((sales.row_type != "Return") & (sales.quantity <= 0)))
check("Price paid > list price",             sales.unit_price_paid > sales.list_price + 0.01)
check("Zero/negative price on a Purchase/Return",
      sales.row_type.isin(["Purchase", "Return"]) & (sales.unit_price_paid <= 0))
check("Repair row not using repair item (R01/R02)",
      sales.row_type.isin(["Repair Drop-off", "Repair Pickup"]) & ~sales.is_repair_item)
check("Purchase/Return row using repair item",
      sales.row_type.isin(["Purchase", "Return"]) & sales.is_repair_item)
check("Repair rows before repair launch (2025-04-01)",
      sales.row_type.isin(["Repair Drop-off", "Repair Pickup"]) & (sales.date < REPAIR_LAUNCH))
check("Tier recorded before loyalty launch",
      sales.tier_at_purchase.notna() & (sales.date < LOYALTY_LAUNCH))
check("Points earned on a repair row",
      sales.is_repair_item & (sales.points_earned.fillna(0) != 0))
check("Customer signup after their first sale",
      customers.set_index("customer_id").signup_date.reindex(sales.groupby("customer_id").date.min().index)
      .gt(sales.groupby("customer_id").date.min()))
check("Loyalty join before program launch", customers.loyalty_join_date < LOYALTY_LAUNCH)
check("Loyalty join before signup",         customers.loyalty_join_date < customers.signup_date)

# Holiday discount check. Discounts apply to PURCHASES only on Black Friday weekend (-25%) and Boxing Week (-30%).
# Returns keep the price originally paid, so discounted Returns appear weeks later: they are valid, not errors.
sales["price_ratio"] = (sales.unit_price_paid / sales.list_price).round(2)

def black_friday_weekend(year):                       # Friday after the 4th Thursday of November, through Sunday
    thu = [d for d in pd.date_range(f"{year}-11-01", f"{year}-11-30") if d.dayofweek == 3][3]
    return thu + pd.Timedelta(days=1), thu + pd.Timedelta(days=3)

buy = sales[sales.row_type == "Purchase"]
exp25 = pd.Series(False, index=buy.index); exp30 = pd.Series(False, index=buy.index)
for y in range(2022, 2027):
    s_, e_ = black_friday_weekend(y); exp25 |= buy.date.between(s_, e_)
    exp30 |= buy.date.between(pd.Timestamp(f"{y}-12-26"), pd.Timestamp(f"{y}-12-31"))   # data shows Boxing Week discount runs Dec 26-31
print("\nPurchase price ratios observed:", buy.price_ratio.round(2).value_counts().head(4).to_dict())
check("25%-off purchases outside Black Friday weekend", (buy.price_ratio == 0.75) & ~exp25)
check("30%-off purchases outside Boxing Week",          (buy.price_ratio == 0.70) & ~exp30)
check("Full-price purchases inside a discount window",   (buy.price_ratio > 0.99) & (exp25 | exp30))
print("Discounted Returns (kept; refund at price paid):", int(((sales.row_type == "Return") & (sales.price_ratio < 0.99)).sum()))

# ---- Return linkage ---------------------------------------------------------------------
ret  = sales[sales.row_type == "Return"]
orig = sales[sales.row_type == "Purchase"][["transaction_id", "item_id", "date", "customer_id"]].drop_duplicates()
lnk  = ret.merge(orig, left_on="original_transaction_id", right_on="transaction_id", how="left", suffixes=("", "_o"))
print("\nReturns with missing original_transaction_id:", ret.original_transaction_id.isna().sum(),
      "| original not found:", lnk.transaction_id_o.isna().sum() - ret.original_transaction_id.isna().sum())
print("Returns dated before original purchase:", (lnk.date < lnk.date_o).sum(),
      "| different customer than original:", (lnk.customer_id != lnk.customer_id_o).sum() - lnk.customer_id_o.isna().sum())

# ---- Repair linkage ---------------------------------------------------------------------
drop = sales[sales.row_type == "Repair Drop-off"]
pick = sales[sales.row_type == "Repair Pickup"]
print("\nRepair pickups with no matching drop-off:", (~pick.original_transaction_id.isin(drop.transaction_id)).sum())
print("Drop-offs never picked up:", (~drop.transaction_id.isin(pick.original_transaction_id)).sum(), f"of {len(drop):,}")
multi = pick[pick.original_transaction_id.duplicated(keep=False)]
print("Drop-offs with >1 pickup row (duplicate pickups):", multi.original_transaction_id.nunique())
pk_dates = pick.merge(drop[["transaction_id", "date"]], left_on="original_transaction_id", right_on="transaction_id", suffixes=("", "_d"))
print("Pickups before their drop-off:", (pk_dates.date < pk_dates.date_d).sum())

# %% [markdown]
# ### 3g. Apply decisions
# - **Duplicate pickups:** keep the earliest pickup per drop-off (cost is incurred once, at drop-off).
# - **Never-picked-up drop-offs:** keep, they still carry repair cost (per brief).
# - Flagged-but-plausible rows are kept; counts are reported above for the methodology slide.

# %%
n_before = len(sales)
is_pick = sales.row_type == "Repair Pickup"
pick_sorted = sales[is_pick].sort_values("datetime")
dup_pick = pd.Series(False, index=sales.index)
dup_pick.loc[pick_sorted.index] = pick_sorted.duplicated("original_transaction_id", keep="first")   # pickups only
log("duplicate repair pickups", dup_pick.sum(), "dropped (kept first pickup)")
sales = sales.loc[~dup_pick].copy()

sales["notes_clean"] = sales["notes"].str.lower().str.strip()
gift = sales.notes_clean.str.contains("gift|xmas|for my sister", na=False)
race = sales.notes_clean.str.contains("race|marathon|half|bmo", na=False)
pil  = sales.notes_clean.str.contains("pilates|reformer", na=False)
reason = sales.notes_clean.str.contains("changed mind|size swap|fit|wrong size|defect", na=False)
sales["note_type"] = np.select(
    [gift, race, pil, (sales.row_type == "Return") & reason, sales.row_type == "Repair Drop-off"],
    ["gift", "race/training", "pilates", "return_reason", "repair_issue"], default="")
print(pd.DataFrame(clean_log))
print(sales.note_type.value_counts().to_dict())

# %% [markdown]
# ## 4. Integration and feature engineering
# Profit = Revenue - production cost - repair cost - redeemed points ($1 per 20 points).
# Returns carry quantity -1, so they reverse revenue and cost (assumption: returned stock is resaleable).

# %%
is_sale = sales.row_type.isin(["Purchase", "Return"])
sales["revenue"]     = np.where(is_sale, sales.quantity * sales.unit_price_paid, 0.0)
sales["prod_cost"]   = np.where(is_sale, sales.quantity * sales.unit_cost, 0.0)
sales["repair_cost"] = np.where(sales.row_type == "Repair Drop-off", sales.unit_cost, 0.0)   # at drop-off, picked up or not

# points_redeemed is spread across rows: sum by transaction, charge once, never sum points_balance_after
txn_redeemed = sales.groupby("transaction_id").points_redeemed.sum().fillna(0)
first_row    = ~sales.duplicated("transaction_id")
sales["redeem_cost"] = np.where(first_row, sales.transaction_id.map(txn_redeemed) / 20, 0.0)
sales["profit"] = sales.revenue - sales.prod_cost - sales.repair_cost - sales.redeem_cost

sales["discounted"] = (sales.row_type == "Purchase") & (sales.price_ratio < 0.99)
for col, f in [("year", "year"), ("month", "month"), ("dow", "dayofweek")]:
    sales[col] = getattr(sales.date.dt, f)
sales["ym"] = sales.date.dt.to_period("M"); sales["quarter"] = sales.date.dt.to_period("Q")
sales["hour"] = pd.to_datetime(sales.time, format="%H:%M:%S", errors="coerce").dt.hour

# Business-event periods (pre-competitor period inferred from the data: dip begins ~Q2 2024)
sales["post_loyalty"] = sales.date >= LOYALTY_LAUNCH
sales["post_repair"]  = sales.date >= REPAIR_LAUNCH
sales["post_website"] = sales.date >= "2025-11-17"
sales["post_manager"] = sales.date >= "2026-02-02"

# ---- Join the three tables (customer_id, item_id) --------------------------------------
df = (sales.drop(columns=["notes_clean"])
      .merge(items.rename(columns={"price": "list_price_item"}), on="item_id", how="left", validate="m:1")
      .merge(customers, on="customer_id", how="left", validate="m:1"))
assert len(df) == len(sales), "join changed row count"

# ---- Customer-level table ---------------------------------------------------------------
P = df[df.row_type.isin(["Purchase", "Return"])]
cust = customers.set_index("customer_id").copy()
g = P.groupby("customer_id")
cust["first_purchase"] = g.date.min(); cust["last_purchase"] = g.date.max()
cust["n_visits"]       = g.transaction_id.nunique()
cust["lifetime_rev"]   = g.revenue.sum()
cust["lifetime_profit"] = df.groupby("customer_id").profit.sum()
cust["recency_days"]   = (DATA_END - cust.last_purchase).dt.days
cust["tenure_years"]   = (DATA_END - cust.signup_date).dt.days / 365.25
cust["is_member"]      = cust.loyalty_join_date.notna()
cust["n_repairs"]      = df[df.row_type == "Repair Drop-off"].groupby("customer_id").size().reindex(cust.index).fillna(0).astype(int)
cust["used_repair"]    = cust.n_repairs > 0
cust["program_group"]  = np.select(
    [cust.is_member & cust.used_repair, cust.is_member, cust.used_repair],
    ["Both", "Loyalty only", "Repair only"], default="Neither")
cust["churned_12m"]    = cust.recency_days > 365
cust["n_interests"]    = cust.interests.str.count(";") + 1
for a in ["Run", "Yoga", "Pilates", "Outdoor", "Lifestyle"]:
    cust[f"int_{a}"] = cust.interests.str.contains(a)

# ---- Transaction-level table (one row per visit) ----------------------------------------
tx = (P.groupby("transaction_id")
        .agg(customer_id=("customer_id", "first"), date=("date", "first"), tier=("tier_at_purchase", "first"),
             items=("quantity", "sum"), revenue=("revenue", "sum"), profit=("profit", "sum"),
             redeem_cost=("redeem_cost", "sum"), points_earned=("points_earned", "sum"),
             points_balance_after=("points_balance_after", "first"),     # same on every row: do NOT sum
             has_discount=("discounted", "max"))
        .reset_index())
tx["points_share_of_basket"] = (tx.redeem_cost / tx.revenue.replace(0, np.nan)).clip(0, 1)

# ---- Final sanity checks ----------------------------------------------------------------
print("df:", df.shape, "| cust:", cust.shape, "| tx:", tx.shape)
print("Net totals ->", df[["revenue", "prod_cost", "repair_cost", "redeem_cost", "profit"]].sum().round(0).to_dict())
assert np.isclose(df.profit.sum(), df.revenue.sum() - df.prod_cost.sum() - df.repair_cost.sum() - df.redeem_cost.sum())
print(cust.program_group.value_counts().to_dict())
