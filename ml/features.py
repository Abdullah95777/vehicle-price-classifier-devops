"""Feature engineering used by training (ml/train.py).

backend/src/Features.php is a line-by-line PHP port of engineer(); the parity
cases written by ml/export_model.py check that both give the same numbers.

Follows the ALY6040 Group 1 report (Sections 6-7): temporal, odometer,
manufacturer, condition, fuel, transmission, body-type and title features,
then a 4-class price label (Budget / Mid-Range / Premium / Luxury).
"""
import numpy as np
import pandas as pd

REFERENCE_YEAR = 2021  # report Sec 6.1: current year (2021) minus manufacturing year

CLASSES = ["Budget", "Mid-Range", "Premium", "Luxury"]
PRICE_BINS = [-np.inf, 8000, 20000, 40000, np.inf]  # report Section 7

LUXURY = {"bmw", "mercedes-benz", "audi", "lexus", "porsche", "jaguar", "land rover",
          "cadillac", "infiniti", "acura", "lincoln", "tesla", "volvo", "genesis",
          "alfa-romeo", "maserati", "ferrari", "aston-martin", "bentley", "rolls-royce",
          "lamborghini", "mclaren"}
RELIABLE = {"toyota", "honda", "nissan", "lexus", "mazda", "subaru", "acura", "hyundai", "kia"}
AMERICAN = {"ford", "chevrolet", "gmc", "ram", "dodge", "jeep", "chrysler", "buick",
            "cadillac", "lincoln", "tesla", "pontiac", "saturn", "mercury", "harley-davidson"}
EUROPEAN = {"bmw", "mercedes-benz", "audi", "volkswagen", "volvo", "porsche", "jaguar",
            "land rover", "mini", "fiat", "alfa-romeo", "ferrari", "aston-martin",
            "bentley", "rolls-royce", "lamborghini", "maserati", "mclaren", "smart"}
JAPANESE = {"toyota", "honda", "nissan", "mazda", "subaru", "mitsubishi", "lexus",
            "acura", "infiniti", "suzuki", "isuzu", "datsun"}
CONDITION_MAP = {"salvage": 0, "fair": 1, "good": 2, "excellent": 3, "like new": 4, "new": 5}

RAW_INPUTS = ["year", "odometer", "manufacturer", "condition", "cylinders", "fuel",
              "title_status", "transmission", "drive", "type"]


def price_category(price):
    return pd.cut(price, bins=PRICE_BINS, labels=CLASSES).astype(str)


def _lower(s):
    return s.astype("string").str.strip().str.lower().fillna("").astype(object)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Raw listing columns -> numeric engineered feature frame (53 columns)."""
    d = df.copy()
    for c in ["manufacturer", "condition", "fuel", "title_status", "transmission", "drive", "type"]:
        d[c] = _lower(d[c]) if c in d else pd.Series("", index=d.index, dtype=object)
    year = pd.to_numeric(d["year"], errors="coerce")
    odo = pd.to_numeric(d["odometer"], errors="coerce").clip(lower=0)
    cyl = pd.to_numeric(d["cylinders"].astype("string").str.extract(r"(\d+)")[0], errors="coerce")

    f = pd.DataFrame(index=d.index)
    # --- 6.1 temporal (10)
    age = (REFERENCE_YEAR - year).clip(lower=0)
    f["year"] = year
    f["vehicle_age"] = age
    f["age_squared"] = age ** 2
    f["is_new"] = (age <= 3).astype(int)
    f["is_old"] = (age >= 15).astype(int)
    f["is_vintage"] = (age >= 25).astype(int)
    f["age_category_numeric"] = pd.cut(age, [-1, 3, 7, 12, 20, np.inf], labels=[1, 2, 3, 4, 5]).astype(float)
    f["decade"] = (year // 10) * 10
    f["is_2010s"] = year.between(2010, 2019).astype(int)
    f["is_2000s"] = year.between(2000, 2009).astype(int)
    # --- 6.2 odometer (11 incl. raw)
    f["odometer"] = odo
    f["log_odometer"] = np.log1p(odo)
    f["sqrt_odometer"] = np.sqrt(odo)
    f["mileage_category_numeric"] = pd.cut(odo, [-1, 30000, 60000, 100000, 150000, 200000, np.inf],
                                           labels=[0, 1, 2, 3, 4, 5]).astype(float)
    f["low_mileage"] = (odo <= 50000).astype(int)
    f["high_mileage"] = (odo >= 100000).astype(int)
    f["very_high_mileage"] = (odo >= 150000).astype(int)
    mpy = odo / age.clip(lower=1)
    f["mileage_per_year"] = mpy
    f["low_mileage_for_age"] = (mpy < 10000).astype(int)
    f["high_mileage_for_age"] = (mpy > 15000).astype(int)
    f["mileage_age_interaction"] = odo * age
    # --- 6.3 manufacturer (6)
    m = d["manufacturer"].fillna("")
    f["is_luxury"] = m.isin(LUXURY).astype(int)
    f["is_reliable"] = m.isin(RELIABLE).astype(int)
    f["is_american"] = m.isin(AMERICAN).astype(int)
    f["is_european"] = m.isin(EUROPEAN).astype(int)
    f["is_japanese"] = m.isin(JAPANESE).astype(int)
    f["brand_tier_numeric"] = np.where(f["is_luxury"] == 1, 3, np.where(f["is_reliable"] == 1, 2, 1))
    # --- 6.4 condition / fuel / transmission / body / title / drive / engine
    cond = d["condition"].map(CONDITION_MAP).astype(float)
    f["condition_numeric"] = cond.fillna(-1).astype(float)
    f["condition_missing"] = cond.isna().astype(int)
    f["is_excellent_or_better"] = (cond >= 3).astype(int)
    f["cylinders"] = cyl
    f["cylinders_missing"] = cyl.isna().astype(int)
    for fu in ["gas", "diesel", "hybrid", "electric"]:
        f[f"fuel_{fu}"] = (d["fuel"] == fu).astype(int)
    f["is_automatic"] = (d["transmission"] == "automatic").astype(int)
    f["is_manual"] = (d["transmission"] == "manual").astype(int)
    t = d["type"].fillna("")
    f["type_suv"] = (t == "suv").astype(int)
    f["type_sedan"] = (t == "sedan").astype(int)
    f["type_truck"] = t.isin(["truck", "pickup"]).astype(int)
    f["type_coupe_convertible"] = t.isin(["coupe", "convertible"]).astype(int)
    f["type_van"] = t.isin(["van", "mini-van", "minivan"]).astype(int)
    f["type_hatch_wagon"] = t.isin(["hatchback", "wagon"]).astype(int)
    ts = d["title_status"].fillna("")
    f["clean_title"] = (ts == "clean").astype(int)
    f["salvage_or_rebuilt"] = ts.isin(["salvage", "rebuilt", "parts only"]).astype(int)
    f["lien_title"] = (ts == "lien").astype(int)
    dr = d["drive"].fillna("")
    f["drive_4wd"] = (dr == "4wd").astype(int)
    f["drive_fwd"] = (dr == "fwd").astype(int)
    f["drive_rwd"] = (dr == "rwd").astype(int)
    return f.astype(float)
