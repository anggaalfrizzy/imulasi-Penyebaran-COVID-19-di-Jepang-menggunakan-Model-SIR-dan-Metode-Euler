# Simulasi COVID-19 di Jepang — Model SIR dengan Metode Euler

Aplikasi web interaktif (Streamlit) untuk simulasi penyebaran COVID-19 di Jepang menggunakan **model SIR** yang diselesaikan dengan **Metode Euler** yang diimplementasikan manual (tanpa solver PDB seperti `odeint`).

Tugas Akhir 09 (TA-09) · Praktikum Pemodelan dan Simulasi
**Angga Al Frizzy H** · NIM 301240053

## Fitur
- Slider parameter **β** (laju penularan), **γ** (laju removal), **N** (populasi efektif), dan **h** (step size).
- Grafik interaktif: **data asli** (kasus aktif) vs **simulasi Euler**, dengan opsi proyeksi ke depan.
- **Mean Squared Error (MSE)** dan RMSE dihitung real-time pada jendela kalibrasi.
- Analisis dampak step size terhadap error numerik.
- Tombol *Kembalikan ke parameter terbaik* (hasil kalibrasi pada notebook).

## Model
```
dS/dt = -β · S · I / N
dI/dt =  β · S · I / N - γ · I
dR/dt =  γ · I
```
Pemetaan data: **I** = kolom `Active`, **R** = `Recovered + Deaths`, **S** = `N − I − R`.
Metode Euler: `y(n+1) = y(n) + h · f(t(n), y(n))`.

## Data
Kaggle — [Novel Corona Virus 2019 Dataset (imdevskp)](https://www.kaggle.com/datasets/imdevskp/corona-virus-report), file `covid_19_clean_complete.csv`, difilter untuk Jepang (22 Januari – 27 Juli 2020) dan disimpan sebagai `dataset.csv`.

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push seluruh isi folder ini ke repositori GitHub (pastikan `.streamlit/config.toml` ikut ter-push).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih **Create app**, lalu arahkan ke repositori, branch, dan file `app.py`.
3. Klik **Deploy**.

## Struktur
```
app.py
dataset.csv
requirements.txt
README.md
.streamlit/config.toml   # tema
```

## Catatan keterbatasan
Jepang mengalami dua gelombang pada 2020, sedangkan SIR dasar hanya menghasilkan satu puncak. Kalibrasi default difokuskan pada gelombang pertama (22 Mar – 25 Mei 2020); lonjakan Juli tidak tertangkap model. Nilai γ dan N adalah **parameter efektif**, bukan nilai klinis.
