import pandas as pd
import numpy as np
import os

AA_ORDER = list("ARNDCQEGHILKMFPSTWYV")

def _parse_aaindex1_txt(path: str) -> pd.DataFrame:
    props = []
    cur_id = None
    cur_desc = None
    cur_vals = []

    def _flush():
        if cur_id is not None and len(cur_vals) == 20:
            props.append([cur_id, cur_desc] + cur_vals)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("H "):
                _flush()
                cur_id = line[2:].strip()
                cur_desc = None
                cur_vals = []
            elif line.startswith("D "):
                cur_desc = line[2:].strip()
            elif line and all(c in "0123456789.-+Ee " for c in line):
                try:
                    cur_vals.extend([float(t) for t in line.split()])
                except:
                    pass
        _flush()

    cols = ["property_id", "description"] + AA_ORDER
    df = pd.DataFrame(props, columns=cols)
    return df

def _load_aaindex_any(path: str) -> pd.DataFrame:
    if path.lower().endswith(".txt"):
        df = _parse_aaindex1_txt(path)
        return df
    df = pd.read_csv(path)
    aa_cols_present = [aa for aa in AA_ORDER if aa in df.columns]
    if len(aa_cols_present) >= 20:
        return df
    cols = set(df.columns)
    col_prop = next((c for c in ["property_id", "prop_id", "PropID", "id", "prop", "PROPERTY", "ACC"] if c in cols), None)
    col_aa   = next((c for c in ["AA", "aa", "amino_acid"] if c in cols), None)
    col_val  = next((c for c in ["value", "val", "score"] if c in cols), None)
    if not (col_prop and col_aa and col_val):
        raise ValueError("Не вдалося авто-розпізнати формат aaindex CSV (очікується wide або long prop/AA/value).")
    df = df[df[col_aa].isin(AA_ORDER)].copy()
    wide = df.pivot_table(index=col_prop, columns=col_aa, values=col_val, aggfunc="mean").reset_index()
    wide = wide.rename(columns={col_prop: "property_id"})
    if "description" not in wide.columns:
        wide["description"] = ""
    return wide[["property_id", "description"] + AA_ORDER]

def _filter_complete(df_wide: pd.DataFrame, min_non_na: int = 20) -> pd.DataFrame:
    aa_only = df_wide[AA_ORDER]
    mask = aa_only.notna().sum(axis=1) >= min_non_na
    return df_wide.loc[mask].reset_index(drop=True)

def _normalize(df_vals: pd.DataFrame, method: str = "zscore") -> pd.DataFrame:
    if method == "none":
        return df_vals.fillna(0.0)
    if method == "zscore":
        mean = df_vals.mean(axis=1)
        std = df_vals.std(axis=1, ddof=0).replace(0, np.nan)
        out = (df_vals.sub(mean, axis=0)).div(std, axis=0)
    elif method == "minmax":
        mn = df_vals.min(axis=1)
        mx = df_vals.max(axis=1)
        out = (df_vals.sub(mn, axis=0)).div((mx - mn).replace(0, np.nan), axis=0)
    else:
        raise ValueError("method ∈ {'zscore','minmax','none'}")
    return out.fillna(0.0)

def generate_physchem_features(
        aaindex_path: str,
        output_dir: str = "output",
        mode: str = "combined",     # "full", "summary", "combined"
        norm_method: str = "zscore"
):
    os.makedirs(output_dir, exist_ok=True)

    df_wide = _load_aaindex_any(aaindex_path)
    for aa in AA_ORDER:
        if aa not in df_wide.columns:
            df_wide[aa] = np.nan
    df_wide = df_wide[["property_id", "description"] + AA_ORDER]

    df_wide = _filter_complete(df_wide, min_non_na=20)

    vals_norm = _normalize(df_wide[AA_ORDER], method=norm_method)

    out_full_path = os.path.join(output_dir, "aaindex_physchem_ALLprops_full.csv")
    out_sum_path  = os.path.join(output_dir, "aaindex_physchem_ALLprops_summary.csv")

    if mode in ("full", "combined"):
        df_full = pd.concat([df_wide[["property_id", "description"]], vals_norm], axis=1)
        df_full.to_csv(out_full_path, index=False, encoding="utf-8")
        print(f"[FULL]  {out_full_path}  rows={df_full.shape[0]}, cols={df_full.shape[1]}")

    if mode in ("summary", "combined"):
        df_sum = vals_norm.T.copy()
        df_sum.insert(0, "AA", df_sum.index)
        df_sum.to_csv(out_sum_path, index=False, encoding="utf-8")
        print(f"[SUMMARY] {out_sum_path}  rows={df_sum.shape[0]}, cols={df_sum.shape[1]}")

    if mode not in ("full", "summary", "combined"):
        raise ValueError("mode ∈ {'full','summary','combined'}")

    idx_path = os.path.join(output_dir, "aaindex_allprops_index.csv")
    pd.DataFrame({
        "prop_id": df_wide["property_id"].astype(str).values,
        "desc": df_wide["description"].astype(str).values
    }).to_csv(idx_path, index=False, encoding="utf-8")
    print(f"[META]  {idx_path}")
