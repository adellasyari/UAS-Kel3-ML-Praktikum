"""
Modul evaluasi model klasifikasi (versi UPGRADE).

Perubahan dari versi awal:
- Tambah metrik: F1-score, Specificity, Sensitivity (standar medical imaging).
- Simpan classification_report sklearn per skenario.
- Confusion matrix & ROC curve lebih kaya (sekarang beneran bermakna karena
  dataset imbalanced dan hasil antar skenario berbeda).
- Semua hasil dirangkum ke hasil_evaluasi.csv dan juga ringkasan_terbaik.json.
"""

import json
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
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)


def _specificity_sensitivity(cm):
    """
    Hitung specificity (TNR) dan sensitivity (TPR) dari confusion matrix biner.
    cm layout: rows=actual, cols=predicted. Kelas 0=NORMAL, 1=PNEUMONIA.
    """
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall positive
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # recall negative
    return specificity, sensitivity


def evaluate_and_save(
    model,
    X_test,
    y_test,
    scenario_name,
    train_time_sec,
    results_dir="../results",
):
    """
    Prediksi -> metrik wajib + bonus -> plot CM & ROC -> simpan hasil.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Prediksi + waktu testing
    start = time.time()
    y_prob = model.predict(X_test, verbose=0).ravel()
    test_time_sec = time.time() - start

    y_pred = (y_prob >= 0.5).astype(int)

    # Metrik wajib
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    # Metrik bonus medical imaging
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    spec, sens = _specificity_sensitivity(cm)

    print("\n" + "=" * 56)
    print(f"=== Hasil Evaluasi: {scenario_name} ===")
    print("=" * 56)
    print(f"Akurasi             : {acc * 100:.2f}%")
    print(f"Presisi             : {prec * 100:.2f}%")
    print(f"Recall (Sensitivity): {rec * 100:.2f}%")
    print(f"Specificity         : {spec * 100:.2f}%")
    print(f"F1-score            : {f1 * 100:.2f}%")
    print(f"AUC / ROC           : {auc:.4f}")
    print(f"Waktu Training      : {train_time_sec:.2f} detik")
    print(f"Waktu Testing       : {test_time_sec:.2f} detik")
    print("\nClassification Report:")
    cls_report = classification_report(
        y_test, y_pred, target_names=["NORMAL", "PNEUMONIA"], digits=4
    )
    print(cls_report)

    # Simpan classification_report ke .txt
    safe = scenario_name.lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
    report_path = os.path.join(results_dir, f"report_{safe}.txt")
    with open(report_path, "w") as f:
        f.write(f"=== {scenario_name} ===\n\n{cls_report}\n")
        f.write(f"Akurasi: {acc*100:.2f}%\nPresisi: {prec*100:.2f}%\n")
        f.write(f"Recall: {rec*100:.2f}%\nSpecificity: {spec*100:.2f}%\n")
        f.write(f"F1: {f1*100:.2f}%\nAUC: {auc:.4f}\n")
        f.write(f"Waktu training: {train_time_sec:.2f}s, testing: {test_time_sec:.2f}s\n")

    # Plot CM + ROC
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["NORMAL", "PNEUMONIA"],
        yticklabels=["NORMAL", "PNEUMONIA"],
        ax=axes[0], cbar_kws={"shrink": 0.75},
    )
    axes[0].set_title(f"Confusion Matrix — {scenario_name}")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, label=f"AUC = {auc:.4f}", color="#dc2626", lw=2.2)
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (AUC=0.5)")
    axes[1].fill_between(fpr, tpr, alpha=0.15, color="#dc2626")
    axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1.02])
    axes[1].set_title(f"ROC Curve — {scenario_name}")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(results_dir, f"eval_{safe}.png")
    plt.savefig(fig_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Update CSV
    csv_path = os.path.join(results_dir, "hasil_evaluasi.csv")
    row = {
        "Skenario": scenario_name,
        "Akurasi (%)": round(acc * 100, 2),
        "Presisi (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "Specificity (%)": round(spec * 100, 2),
        "F1 (%)": round(f1 * 100, 2),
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

    print(f"Grafik disimpan     : {fig_path}")
    print(f"Tabel diperbarui    : {csv_path}")
    print(f"Report diperbarui   : {report_path}")

    return row


def pick_best_and_summarize(results_dir="../results"):
    """
    Pilih model terbaik berdasarkan F1-score (bukan akurasi, karena data imbalanced!).
    Simpan ringkasan ke results/ringkasan_terbaik.json.
    """
    csv_path = os.path.join(results_dir, "hasil_evaluasi.csv")
    if not os.path.exists(csv_path):
        print("CSV hasil evaluasi belum ada.")
        return None

    df = pd.read_csv(csv_path)
    # Primary: F1 tertinggi. Secondary: AUC. Tertiary: waktu training terkecil.
    df_sorted = df.sort_values(
        by=["F1 (%)", "AUC_ROC", "Waktu_Training (s)"],
        ascending=[False, False, True],
    )
    best = df_sorted.iloc[0].to_dict()

    print("\n" + "=" * 56)
    print("=== MODEL TERBAIK (berdasarkan F1 > AUC > Waktu) ===")
    print("=" * 56)
    for k, v in best.items():
        print(f"{k:22s}: {v}")

    # Mapping ke file keras
    safe = best["Skenario"].lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "")
    # File keras-nya pakai nama skenario_N
    for n in range(1, 7):
        if best["Skenario"].startswith(f"Skenario {n}"):
            best["model_keras_file"] = f"model_skenario_{n}.keras"
            break

    out_path = os.path.join(results_dir, "ringkasan_terbaik.json")
    with open(out_path, "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nRingkasan disimpan: {out_path}")

    return best
