"""
Jalankan 6 skenario berturut-turut, lalu rekap + pilih model terbaik.

Cara pakai dari root project:
    cd experiments
    python run_all.py

atau dari root:
    python experiments/run_all.py
"""

import importlib.util
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _common import RESULTS_DIR, banner  # noqa: E402
from src.evaluation import pick_best_and_summarize  # noqa: E402

SCENARIO_FILES = [
    "01_baseline_resnet.py",
    "02_pca_resnet.py",
    "03_smote_resnet.py",
    "04_ros_resnet.py",
    "05_pca_smote_resnet.py",
    "06_pca_ros_resnet.py",
]


def _load_and_run(filepath, mod_label):
    """Load module by file path (karena nama mulai dengan angka)."""
    spec = importlib.util.spec_from_file_location(mod_label, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_label] = mod
    spec.loader.exec_module(mod)
    if hasattr(mod, "main"):
        mod.main()


def main():
    overall_start = time.time()
    failed = []

    for fname in SCENARIO_FILES:
        fpath = os.path.join(HERE, fname)
        label = f"skenario_{fname[:2]}"
        banner(f"Menjalankan {fname}")
        t0 = time.time()
        try:
            _load_and_run(fpath, label)
            print(f"\n[OK] {fname} selesai dalam {time.time()-t0:.1f} detik.")
        except Exception as e:
            print(f"\n[GAGAL] {fname}: {e}")
            traceback.print_exc()
            failed.append(fname)

    total = time.time() - overall_start
    print("\n" + "=" * 60)
    print(f"Total durasi 6 skenario: {total/60:.1f} menit")
    if failed:
        print(f"Skenario GAGAL : {failed}")
    else:
        print("Semua 6 skenario BERHASIL.")
    print("=" * 60)

    pick_best_and_summarize(results_dir=RESULTS_DIR)


if __name__ == "__main__":
    main()
