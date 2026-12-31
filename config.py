import os

# folder that contains ptbxl/
DEFAULT_DATA_ROOT = "datasets"

DATA_ROOT = os.environ.get("ECG_DATA_ROOT") or DEFAULT_DATA_ROOT

DATA_PATHS = {
    "ptbxl": os.path.join(DATA_ROOT, "ptbxl"),
}


# check that the data can be found
if __name__ == "__main__":
    print(f"ECG_DATA_ROOT = {os.environ.get('ECG_DATA_ROOT')!r}  ->  DATA_ROOT = {DATA_ROOT}")
    p = DATA_PATHS["ptbxl"]
    for name in ("ptbxl_database.csv", "scp_statements.csv", "records500"):
        ok = "OK     " if os.path.exists(os.path.join(p, name)) else "MISSING"
        print(f"  [{ok}] {os.path.join(p, name)}")
