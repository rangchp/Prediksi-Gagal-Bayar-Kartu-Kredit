# Prediksi Gagal Bayar Nasabah Kartu Kredit

Proyek UAS mata kuliah Kecerdasan Buatan (TIF16), Program Studi Informatika, Fakultas Teknologi dan Desain, Universitas Bunda Mulia.

Proyek ini memprediksi apakah seorang nasabah kartu kredit akan gagal bayar (*default*) pada bulan berikutnya, berdasarkan data diri, limit kredit, serta riwayat tagihan dan pembayaran selama enam bulan terakhir. Kami membandingkan Logistic Regression sebagai baseline dan Random Forest sebagai pembanding, lalu menampilkan hasilnya dalam dashboard Streamlit.

## Dashboard

https://prediksi-gagal-bayar-kartu-kredit-uas-ai.streamlit.app/

> **Catatan:** dashboard ini memakai Streamlit Community Cloud versi gratis, sehingga aplikasi akan "tidur" kalau beberapa lama tidak dibuka. Kalau muncul pesan bahwa aplikasi sedang tidur, klik tombol **Yes, get this app back up!** lalu tunggu sekitar satu menit sampai dashboard tampil.

Halaman yang tersedia:

- **Ringkasan**: gambaran umum data dan pola gagal bayar.
- **Analisis Data**: filter berdasarkan jenis kelamin, pendidikan, status nikah, dan usia.
- **Prediksi Nasabah**: memprediksi risiko gagal bayar untuk satu nasabah.
- **Prediksi Massal**: memprediksi banyak nasabah sekaligus dari file CSV.
- **Performa Model**: perbandingan metrik, kurva ROC, dan confusion matrix kedua model.

Nilai uang di dashboard ditampilkan dalam Rupiah (kurs asumsi Rp500 per NT$), sedangkan model tetap bekerja dengan satuan asli dataset.

## Hasil

Evaluasi pada data uji (5.993 nasabah):

| Metrik | Logistic Regression | Random Forest |
|---|---|---|
| ROC-AUC | 0,719 | 0,774 |
| Recall | 0,632 | 0,600 |
| Precision | 0,372 | 0,482 |
| F1-Score | 0,468 | 0,535 |
| Accuracy | 0,682 | 0,769 |

Random Forest kami pilih sebagai model yang lebih sesuai karena unggul pada ROC-AUC, precision, F1, dan akurasi, dengan jumlah alarm palsu yang jauh lebih sedikit.

## Dataset

Default of Credit Card Clients dari UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Berisi 30.000 nasabah kartu kredit sebuah bank di Taiwan pada periode April sampai September 2005 (Yeh dan Lien, 2009).

## Isi Repository

```
├── UAS_Credit_Default.ipynb   notebook: prapemrosesan, EDA, pemodelan, evaluasi
├── dashboard/app.py           kode dashboard Streamlit
├── .streamlit/config.toml     tema dashboard
├── models/                    model hasil pelatihan
├── data/                      dataset mentah dan data yang sudah dibersihkan
├── figures/                   grafik dari notebook
└── requirements.txt           daftar library
```

## Cara Menjalankan

Pasang library yang dibutuhkan:

```
pip install -r requirements.txt
```

Jalankan notebook dari atas sampai bawah:

```
jupyter notebook UAS_Credit_Default.ipynb
```

Jalankan dashboard dari folder utama repository:

```
streamlit run dashboard/app.py
```

## Kelompok

| Nama | NIM |
|---|---|
| Tarangga Chardaputera | 32250091 |
| Jovan Arnold Widihardja Sihotang | 32250082 |
