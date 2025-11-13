import os, re
import pandas as pd

TOP300_FILE = "../output/physchem_top300_by_shap.csv"
FULL_FILE = "../output/aaindex_physchem_ALLprops_full.csv"
SUMMARY_FILE = "../output/aaindex_physchem_ALLprops_summary.csv"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

top = pd.read_csv(TOP300_FILE)
def prop_to_num(s):
    m = re.match(r"prop_(\d+)$", str(s).strip())
    return int(m.group(1)) if m else None
top["prop_num"] = top["prop"].apply(prop_to_num)
top = top.dropna(subset=["prop_num"]).astype({"prop_num":"int"})

df_full = pd.read_csv(FULL_FILE)
row_idx = [i-1 for i in top["prop_num"]]
full_300 = df_full.iloc[row_idx].copy()

df_sum = pd.read_csv(SUMMARY_FILE)
sum_cols = [c for c in df_sum.columns if c != "AA"]
want_cols = ["AA"] + [str(i-1) for i in top["prop_num"] if str(i-1) in sum_cols]
summary_300 = df_sum[want_cols].copy()

full_out = os.path.join(OUT_DIR, "aaindex_physchem_top300_full.csv")
sum_out  = os.path.join(OUT_DIR, "aaindex_physchem_top300_summary.csv")
full_300.to_csv(full_out, index=False)
summary_300.to_csv(sum_out, index=False)

map_rows = []
for k in top["prop_num"]:
    r = df_full.iloc[k-1]
    map_rows.append({
        "prop": f"prop_{k}",
        "prop_num": k,
        "property_id": r.get("property_id"),
        "description": r.get("description"),
        "summary_col": str(k-1)
    })
pd.DataFrame(map_rows).to_csv(os.path.join(OUT_DIR, "aaindex_physchem_top300_mapping.csv"), index=False)

print("Done:", full_out, sum_out)
