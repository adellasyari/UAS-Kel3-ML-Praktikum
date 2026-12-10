"""
Modul evaluasi model klasifikasi:
Akurasi, Presisi, Recall, AUC/ROC, Waktu Komputasi (Training & Testing),
Confusion Matrix, serta penyimpanan hasil ke CSV.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)


def evaluate_and_save(
    model,
    X_test,
    y_test,
    scenario_name,
    train_time_sec,
    results_dir="../results",
):
    """
    Melakukan prediksi pada data test, menghitung seluruh metrik wajib,
    menampilkan & menyimpan grafik Confusion Matrix + ROC Curve,
    dan menyimpan ringkasan ke results/hasil_evaluasi.csv.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Catat waktu testing
    start_test = time.time()
    y_prob = model.predict(X_test, verbose=0).ravel()
    test_time_sec = time.time() - start_test

    y_pred = (y_prob >= 0.5).astype(int)

    # Hitung metrik wajib
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n=== Hasil Evaluasi: {scenario_name} ===")
    print(f"Akurasi         : {acc * 100:.2f}%")
    print(f"Presisi         : {prec * 100:.2f}%")
    print(f"Recall          : {rec * 100:.2f}%")
    print(f"AUC / ROC       : {auc:.4f}")
    print(f"Waktu Training  : {train_time_sec:.2f} detik")
    print(f"Waktu Testing   : {test_time_sec:.2f} detik")

    # Plot Confusion Matrix & ROC Curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["NORMAL", "PNEUMONIA"],
        yticklabels=["NORMAL", "PNEUMONIA"],
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix - {scenario_name}")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="darkorange", lw=2)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title(f"ROC Curve - {scenario_name}")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    safe_name = scenario_name.lower().replace(" ", "_").replace("+", "plus")
    fig_path = os.path.join(results_dir, f"eval_{safe_name}.png")
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Simpan ke tabel perbandingan CSV
    csv_path = os.path.join(results_dir, "hasil_evaluasi.csv")
    row = {
        "Skenario": scenario_name,
        "Akurasi (%)": round(acc * 100, 2),
        "Presisi (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "AUC_ROC": round(auc, 4),
        "Waktu_Training (s)": round(train_time_sec, 2),
        "Waktu_Testing (s)": round(test_time_sec, 2),
    }

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df[df["Skenario"] != scenario_name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(csv_path, index=False)
    print(f"Grafik disimpan ke : {fig_path}")
    print(f"Tabel diperbarui di: {csv_path}")

    return row

