import pandas as pd
import subprocess
import os
from glob import glob

input_file  = os.path.abspath("../data/cut_data/CPLM_dataset_1_10000.txt")
output_file = os.path.abspath("../output/newPsePSSM_data.csv")

blast_bin = r"D:\blast-2.16.0+\bin\psiblast.exe"
blast_db  = r"C:\Disk_D\University\DIPLOM\test_XGBoost\test_XGBoost\data\BLAST_data\swissprot"

num_threads = str(max(1, (os.cpu_count() or 2) - 8))

out_dir = os.path.abspath("../output")
os.makedirs(out_dir, exist_ok=True)
err_log = os.path.join(out_dir, "psiblast_errors.log")

lag = 5

REMOVE_AFTER_SUCCESS = True
KEEP_ON_ERROR = True

def cleanup_artifacts(pid):
    for ext in (".fasta", ".pssm", ".blast.txt"):
        p = os.path.join(out_dir, f"{pid}{ext}")
        try:
            if os.path.exists(p):
                os.remove(p)
        except PermissionError:
            pass

def check_blast_setup():
    if not os.path.isfile(blast_bin):
        raise FileNotFoundError(f"psiblast не знайдено: {blast_bin}")
    db_base = blast_db
    if not (os.path.isfile(db_base + ".pin") and os.path.isfile(db_base + ".psq") and os.path.isfile(db_base + ".phr")):
        files_here = "; ".join(glob(db_base + ".*"))
        raise FileNotFoundError(
            "BLAST-базу не знайдено або це не protein-DB.\n"
            f"Очікувались файли: {db_base}.pin/.psq/.phr\n"
            f"Знайдено: {files_here or '(нічого)'}"
        )
    tp = os.path.join(out_dir, "_write_test.tmp")
    with open(tp, "w") as f: f.write("ok")
    os.remove(tp)

check_blast_setup()

sequences = {}
with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) >= 7:
            protein_id, sequence = parts[1], parts[6]
            if protein_id not in sequences:
                sequences[protein_id] = sequence

def run_psiblast(seq, protein_id):
    fasta_path = os.path.join(out_dir, f"{protein_id}.fasta")
    pssm_path  = os.path.join(out_dir, f"{protein_id}.pssm")
    blast_path = os.path.join(out_dir, f"{protein_id}.blast.txt")

    with open(fasta_path, "w") as f:
        f.write(f">query\n{seq}\n")

    command = [
        blast_bin,
        "-query", fasta_path,
        "-db", blast_db,
        "-num_iterations", "3",
        "-evalue", "0.001",
        "-num_threads", num_threads,
        "-out_ascii_pssm", pssm_path,
        "-out", blast_path
    ]

    proc = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=False
    )
    if proc.returncode != 0 or (not os.path.exists(pssm_path)):
        with open(err_log, "a", encoding="utf-8") as lf:
            lf.write(f"[{protein_id}] RETURN={proc.returncode}\nCMD: {' '.join(command)}\n"
                     f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}\n{'-'*60}\n")
        raise RuntimeError(f"PSI-BLAST невдача для {protein_id} (див. {err_log})")

    return pssm_path

def parse_pssm(filepath):
    with open(filepath, "r", errors="ignore") as f:
        lines = f.readlines()
    matrix = []
    for line in lines:
        line = line.strip()
        if line and line[0].isdigit():
            parts = line.split()
            if len(parts) >= 22:
                try:
                    row = list(map(int, parts[2:22]))
                    matrix.append(row)
                except ValueError:
                    continue
    if not matrix:
        raise ValueError("Порожня або некоректна PSSM-матриця")
    return pd.DataFrame(matrix, columns=list("ARNDCQEGHILKMFPSTWYV"))

def compute_psepssm(df, lag):
    avg_vector = df.mean().tolist()
    corr_vector = []
    data = df.values
    for i in range(data.shape[1]):
        for l in range(1, lag + 1):
            if data.shape[0] > l:
                diffs = data[:-l, i] - data[l:, i]
                corr_vector.append((diffs ** 2).mean())
            else:
                corr_vector.append(0.0)
    return avg_vector + corr_vector

processed = set()
if os.path.exists(output_file):
    try:
        df_old = pd.read_csv(output_file)
        if "ProteinID" in df_old.columns:
            processed = set(df_old["ProteinID"].astype(str))
    except Exception:
        pass

file_exists = os.path.exists(output_file)
wrote_header = file_exists

def append_row(protein_id, vector):
    global wrote_header
    cols = ["ProteinID"] + [f"f{i}" for i in range(len(vector))]
    df = pd.DataFrame([[protein_id] + vector], columns=cols)
    if not wrote_header:
        df.to_csv(output_file, index=False, mode="w")
        wrote_header = True
    else:
        df.to_csv(output_file, index=False, mode="a", header=False)

total = len(sequences)
ok, skipped = 0, 0

for i, (pid, seq) in enumerate(sequences.items(), start=1):
    if pid in processed:
        skipped += 1
        continue

    success = False
    try:
        print(f"{i}/{total}: {pid}")
        pssm_path = run_psiblast(seq, pid)
        df_pssm = parse_pssm(pssm_path)
        vec = compute_psepssm(df_pssm, lag)
        append_row(pid, vec)
        ok += 1
        success = True
    except Exception as e:
        with open(err_log, "a", encoding="utf-8") as lf:
            lf.write(f"[{pid}] PYTHON ERROR: {e}\n{'-'*60}\n")
        print(f"Пропущено {pid}: {e}")
    finally:
        if (success and REMOVE_AFTER_SUCCESS) or (not success and not KEEP_ON_ERROR):
            cleanup_artifacts(pid)


print(f"\nГотово. Успішно: {ok}, пропущено: {total - skipped - ok}, вже були в файлі: {skipped}.")
print(f"Вихідний CSV: {output_file}")
print(f"Логи помилок (якщо були): {err_log}")
