# Dataset Chest X-Ray Images (Pneumonia)

Folder ini digunakan untuk menyimpan dataset secara **lokal** (tidak di-upload ke GitHub karena ukuran file gambar besar).

## Link Dataset
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## Cara Menyiapkan Dataset
1. Download dataset dari link Kaggle di atas.
2. Ekstrak arsip ZIP ke dalam folder `data/` ini sehingga strukturnya menjadi seperti berikut (atau sesuaikan path di notebook):
   ```text
   data/
   └── chest_xray/
       ├── train/
       ├── test/
       └── val/
   ```
3. Pastikan file gambar (`.jpeg`, `.png`, dll.) **tidak** muncul saat menjalankan `git status` (sudah ditangani oleh `.gitignore`).

