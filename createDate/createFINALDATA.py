import pandas as pd
import numpy as np
import json

def generate_Xy(input_file: str,
                psepssm_file: str,
                output_file: str,
                lag: int = 5,
                physchem_file: str = None,
                use_one_hot: bool = True,
                window_size: int = 41,
                one_hot_radius: int = 5,
                max_pos: int | None = None,
                max_neg: int | None = None,
                use_struct_features: bool = False,
                use_pse_dwt: bool = False,
                pse_dwt_wavelet: str = "db1"
                ):
    assert window_size % 2 == 1, "window_size має бути непарним"
    assert one_hot_radius >= 0, "one_hot_radius має бути >= 0"
    half_window = window_size // 2
    one_hot_len = 2 * one_hot_radius + 1

    aa_order = list("ARNDCQEGHILKMFPSTWYV")
    aa_list = aa_order + ["X"]
    aa_to_index = {aa: i for i, aa in enumerate(aa_list)}
    STANDARD_AA = set(aa_order)

    HYDROPHOBIC = set(list("VILFMWHY"))
    ACIDIC = set(list("ED"))

    def _make_struct_context_features(window_seq: str) -> np.ndarray:
        center = len(window_seq) // 2

        aa_m1 = window_seq[center - 1] if center - 1 >= 0 else "X"
        aa_p2 = window_seq[center + 2] if center + 2 < len(window_seq) else "X"
        aa_p3 = window_seq[center + 3] if center + 3 < len(window_seq) else "X"

        is_hydrophobic_m1 = 1.0 if aa_m1 in HYDROPHOBIC else 0.0
        is_acidic_p2 = 1.0 if aa_p2 in ACIDIC else 0.0
        is_psiKxE_like = 1.0 if (is_hydrophobic_m1 == 1.0 and is_acidic_p2 == 1.0) else 0.0
        has_E_or_D_p3 = 1.0 if aa_p3 in ACIDIC else 0.0

        start = max(0, center - 2)
        end = min(len(window_seq), center + 3)
        local_subseq = window_seq[start:end]
        local_DE_in_minus2_plus2 = 1.0 if any(ch in ACIDIC for ch in local_subseq) else 0.0

        return np.array([
            is_hydrophobic_m1,
            is_acidic_p2,
            is_psiKxE_like,
            has_E_or_D_p3,
            local_DE_in_minus2_plus2
        ], dtype=np.float32)

    sumo_labels = {}
    cplm_ids = {}
    protein_sequences = {}

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 7:
                cplm_id = parts[0]
                protein_id = parts[1]
                pos = int(parts[2])
                label = 1 if parts[3] == "Sumoylation" else 0
                seq = parts[6]
                if not all(ch in STANDARD_AA for ch in seq):
                    continue
                sumo_labels[(protein_id, pos)] = label
                cplm_ids[(protein_id, pos)] = cplm_id
                protein_sequences[protein_id] = seq

    psepssm_df = pd.read_csv(psepssm_file)
    if "ProteinID" not in psepssm_df.columns:
        raise ValueError("Очікується колонка 'ProteinID' у файлі PsePSSM (без SiteID).")

    f_cols = [c for c in psepssm_df.columns if str(c).lower().startswith("f")]
    if not f_cols:
        f_cols = [c for c in psepssm_df.columns if c != "ProteinID"]
    if not f_cols or len(f_cols) < 20:
        raise ValueError("Файл PsePSSM не містить валідних f-колонок.")
    f_cols = sorted(f_cols, key=lambda n: int(''.join(ch for ch in str(n) if ch.isdigit()) or 0))

    max_lag_available = (len(f_cols) - 20) // 20
    if lag < 1 or lag > max_lag_available:
        raise ValueError(f"Некоректний lag={lag}. Доступно 1..{max_lag_available}")
    pse_len_needed = 20 + 20 * lag

    if use_pse_dwt:
        try:
            import pywt
        except ImportError:
            raise RuntimeError("use_pse_dwt=True, але pywt не встановлено. Встанови 'pywt' (PyWavelets).")

    psepssm_dict = {}
    for _, row in psepssm_df.iterrows():
        pid = str(row["ProteinID"])
        vec = row[f_cols].values.astype(np.float32)[:pse_len_needed]
        if vec.shape[0] == pse_len_needed:
            if use_pse_dwt:
                cA, _ = pywt.dwt(vec, pse_dwt_wavelet)
                psepssm_dict[pid] = cA.astype(np.float32)
            else:
                psepssm_dict[pid] = vec

    if use_pse_dwt:
        dummy = np.zeros(pse_len_needed, dtype=np.float32)
        import pywt
        cA_dummy, _ = pywt.dwt(dummy, pse_dwt_wavelet)
        pse_final_len = len(cA_dummy)
    else:
        pse_final_len = pse_len_needed

    aa_physchem_props = None
    physchem_prop_names = None
    physchem_mode = None
    if physchem_file is not None:
        df_phys = pd.read_csv(physchem_file)
        if "A" in df_phys.columns:
            n_props = df_phys.shape[0]
            aa_physchem_props = {aa: df_phys[aa].values.tolist() for aa in aa_order}
            aa_physchem_props["X"] = [0.0]*n_props
            physchem_prop_names = [f"prop_{i+1}" for i in range(n_props)]
            physchem_mode = "FULL"
        elif "AA" in df_phys.columns:
            df_phys = df_phys.set_index("AA")
            physchem_prop_names = [c for c in df_phys.columns if c != "AA"]
            n_props = len(physchem_prop_names)
            aa_physchem_props = {aa: df_phys.loc[aa].values.tolist() for aa in aa_order}
            aa_physchem_props["X"] = [0.0]*n_props
            physchem_mode = "SUMMARY"
        else:
            raise ValueError("Невідомий формат physchem_file")

    feature_map_rows = []
    f_idx = 1

    if use_one_hot and one_hot_len > 0:
        for rpos in range(-one_hot_radius, one_hot_radius + 1):
            for aa in aa_list:
                feature_map_rows.append({
                    "f": f"f{f_idx}",
                    "source": "onehot_local",
                    "position": int(rpos),
                    "aa": aa,
                    "prop": None,
                    "lag": None,
                    "pssm_aa": None,
                    "description": f"Local one-hot: позиція {rpos:+d} навколо Lys, AA={aa}"
                })
                f_idx += 1

    if aa_physchem_props is not None and physchem_prop_names is not None:
        for pos_i in range(window_size):
            rpos = pos_i - half_window
            for prop_name in physchem_prop_names:
                feature_map_rows.append({
                    "f": f"f{f_idx}",
                    "source": f"physchem_{physchem_mode.lower()}",
                    "position": int(rpos),
                    "aa": None,
                    "prop": str(prop_name),
                    "lag": None,
                    "pssm_aa": None,
                    "description": f"Physchem: позиція {rpos:+d}, властивість={prop_name}"
                })
                f_idx += 1

    if use_struct_features:
        struct_feature_names = [
            "is_hydrophobic_m1",
            "is_acidic_p2",
            "is_psiKxE_like",
            "has_E_or_D_p3",
            "local_DE_in_minus2_plus2"
        ]
        for sf_name in struct_feature_names:
            feature_map_rows.append({
                "f": f"f{f_idx}",
                "source": "struct_context",
                "position": None,
                "aa": None,
                "prop": sf_name,
                "lag": None,
                "pssm_aa": None,
                "description": f"Struct-context feature: {sf_name}"
            })
            f_idx += 1

    if use_pse_dwt:
        for i in range(pse_final_len):
            feature_map_rows.append({
                "f": f"f{f_idx}",
                "source": "psepssm_dwt",
                "position": None,
                "aa": None,
                "prop": f"dwt_cA_{i}",
                "lag": None,
                "pssm_aa": None,
                "description": f"PsePSSM DWT coeff {i}"
            })
            f_idx += 1
    else:
        for aa in aa_order:
            feature_map_rows.append({
                "f": f"f{f_idx}", "source": "psepssm", "position": None,
                "aa": None, "prop": None, "lag": 0, "pssm_aa": aa,
                "description": f"PsePSSM: середнє, AA={aa}"
            })
            f_idx += 1
        for L in range(1, lag + 1):
            for aa in aa_order:
                feature_map_rows.append({
                    "f": f"f{f_idx}", "source": "psepssm", "position": None,
                    "aa": None, "prop": None, "lag": int(L), "pssm_aa": aa,
                    "description": f"PsePSSM: лаг L={L}, AA={aa}"
                })
                f_idx += 1

    X, y = [], []
    cplm_obj_ids_col = []
    protein_ids_col = []
    site_pos_col = []

    skipped_no_pse, total_sites = 0, 0
    taken_pos, taken_neg = 0, 0
    need_pos = max_pos if (isinstance(max_pos, int) and max_pos > 0) else None
    need_neg = max_neg if (isinstance(max_neg, int) and max_neg > 0) else None
    finished = False

    for protein_id, sequence in protein_sequences.items():
        if finished:
            break

        vec_pse = psepssm_dict.get(protein_id)
        if vec_pse is None:
            skipped_no_pse += sequence.count("K")
            continue

        k_positions = [i for i, aa in enumerate(sequence) if aa == "K"]
        for k0 in k_positions:
            if finished:
                break

            total_sites += 1
            pos1 = k0 + 1
            label = sumo_labels.get((protein_id, pos1), 0)
            cplm_obj_id = cplm_ids.get((protein_id, pos1), "")  # для негативів буде ""

            if need_pos is not None or need_neg is not None:
                if label == 1 and need_pos is not None and taken_pos >= need_pos:
                    continue
                if label == 0 and need_neg is not None and taken_neg >= need_neg:
                    continue

            left_needed = half_window
            right_needed = half_window
            left_part = sequence[max(0, k0 - left_needed):k0]
            right_part = sequence[k0 + 1:min(len(sequence), k0 + right_needed + 1)]
            left_padding = "X" * (left_needed - len(left_part))
            right_padding = "X" * (right_needed - len(right_part))
            window_seq = left_padding + left_part + sequence[k0] + right_part + right_padding
            if len(window_seq) != window_size:
                continue

            if use_one_hot and one_hot_len > 0:
                c = half_window
                s = c - one_hot_radius
                e = c + one_hot_radius + 1
                local_seq = window_seq[s:e]
                onehot = np.zeros((one_hot_len, 21), dtype=np.float32)
                for i, aa_char in enumerate(local_seq):
                    onehot[i, aa_to_index.get(aa_char, 20)] = 1.0
                onehot_flat = onehot.flatten()
            else:
                onehot_flat = np.array([], dtype=np.float32)

            if aa_physchem_props is not None:
                physchem_window = [aa_physchem_props[aa_char] for aa_char in window_seq]
                physchem_flat = np.array(physchem_window, dtype=np.float32).flatten()
            else:
                physchem_flat = np.array([], dtype=np.float32)

            if use_struct_features:
                struct_feats = _make_struct_context_features(window_seq)
            else:
                struct_feats = np.array([], dtype=np.float32)

            feature_vector = np.concatenate([onehot_flat, physchem_flat, struct_feats, vec_pse])

            if need_pos is not None or need_neg is not None:
                if label == 1:
                    if need_pos is not None and taken_pos >= need_pos:
                        continue
                    taken_pos += 1
                else:
                    if need_neg is not None and taken_neg >= need_neg:
                        continue
                    taken_neg += 1

            X.append(feature_vector)
            y.append(label)
            cplm_obj_ids_col.append(cplm_obj_id)
            protein_ids_col.append(protein_id)
            site_pos_col.append(pos1)

            if (need_pos is not None and taken_pos >= need_pos) and \
               (need_neg is not None and taken_neg >= need_neg):
                finished = True

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print(f"Усього K-сайтів у послідовностях: {total_sites}")
    print(f"Пропущено сайтів через відсутній PsePSSM для білка: {skipped_no_pse}")
    if need_pos or need_neg:
        print(f"Відібрано (ліміти): pos={taken_pos}, neg={taken_neg}, разом={X.shape[0]}")
    else:
        print(f"До навчання відібрано: {X.shape[0]} прикладів")
    print(f"Форма X: {X.shape}, y: {y.shape}")

    feature_names = [f"f{i}" for i in range(1, X.shape[1] + 1)]
    df_X = pd.DataFrame(X, columns=feature_names)
    df_X["label"] = y
    df_X["cplm_obj_id"] = cplm_obj_ids_col
    df_X["protein_id"] = protein_ids_col
    df_X["site_pos"] = site_pos_col

    df_X.to_csv(output_file, index=False)
    print(f"Дані збережено у файл: {output_file}")

    feature_map_path = output_file + "_feature_map.csv"
    pd.DataFrame(feature_map_rows).to_csv(feature_map_path, index=False, encoding="utf-8")
    print(f"Мапу ознак збережено: {feature_map_path}")

    onehot_count = (one_hot_len * 21) if use_one_hot and one_hot_len > 0 else 0
    physchem_count = (window_size * len(physchem_prop_names)) if (aa_physchem_props is not None and physchem_prop_names is not None) else 0
    struct_count = 5 if use_struct_features else 0

    meta = {
        "window_size": window_size,
        "half_window": half_window,
        "one_hot_radius": one_hot_radius,
        "one_hot_len": one_hot_len,
        "aa_order": aa_order,
        "aa_list": aa_list,
        "use_one_hot": use_one_hot,
        "physchem_mode": physchem_mode,
        "physchem_props_count": None if physchem_prop_names is None else len(physchem_prop_names),
        "physchem_prop_names": physchem_prop_names,
        "lag": lag,
        "use_struct_features": use_struct_features,
        "use_pse_dwt": use_pse_dwt,
        "pse_dwt_wavelet": pse_dwt_wavelet,
        "psepssm_feature_len": pse_final_len,
        "psepssm_feature_cols_used": f_cols[:pse_len_needed],
        "limits": {"max_pos": max_pos, "max_neg": max_neg,
                   "taken_pos": int(taken_pos), "taken_neg": int(taken_neg)},
        "sections": {
            "onehot_local": {
                "count": onehot_count,
                "start": 1 if onehot_count > 0 else None,
                "end": onehot_count if onehot_count > 0 else None
            },
            "physchem": {
                "count": physchem_count,
                "start": (onehot_count + 1) if physchem_count > 0 else None,
                "end": (onehot_count + physchem_count) if physchem_count > 0 else None
            },
            "struct_context": {
                "count": struct_count,
                "start": (onehot_count + physchem_count + 1) if struct_count > 0 else None,
                "end": (onehot_count + physchem_count + struct_count) if struct_count > 0 else None
            },
            "psepssm_dwt" if use_pse_dwt else "psepssm": {
                "count": pse_final_len,
                "start": (onehot_count + physchem_count + struct_count + 1),
                "end": (onehot_count + physchem_count + struct_count + pse_final_len)
            }
        }
    }
    with open(output_file + "_feature_map.json", "w", encoding="utf-8") as jf:
        json.dump(meta, jf, ensure_ascii=False, indent=2)
    print(f"Метадані ознак збережено: {output_file + '_feature_map.json'}")
