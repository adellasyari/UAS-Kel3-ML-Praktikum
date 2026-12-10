"""
Script untuk menjalankan seluruh Skenario 1 s/d 6 secara berurutan.
Jalankan: python experiments/run_all.py
"""

import importlib.util
import os

EXPERIMENTS_DIR = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    "01_baseline_resnet.py",
    "02_pca_resnet.py",
    "03_smote_resnet.py",
    "04_ros_resnet.py",
    "05_pca_smote_resnet.py",
    "06_pca_ros_resnet.py",
]


def run_script(filename):
    path = os.path.join(EXPERIMENTS_DIR, filename)
    spec = importlib.util.spec_from_file_location("exp_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"\n{'=' * 60}")
    print(f"MENJALANKAN: {filename}")
    print(f"{'=' * 60}")
    mod.main()


if __name__ == "__main__":
    for script in SCRIPTS:
        run_script(script)
    print("\nSemua skenario 1 s/d 6 selesai dijalankan!")

