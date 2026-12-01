# Ruang Motif

Aplikasi demo klasifikasi motif batik Tsabita Arni Safitri Azzila dan Asa Saila Rahma, Informatika UMM. Empat checkpoint MobileNetV3-Small tersedia di dalam paket. Inferensi menggunakan CPU. Setelah instalasi, aplikasi lokal bisa dijalankan tanpa internet.

## Jalankan di Windows

1. Instal Python **3.12 64-bit**. Ekstrak ZIP terlebih dahulu.
2. Masuk ke folder **Batik** yang berisi **app.py**. Klik bilah alamat File Explorer, ketik **powershell**, lalu tekan Enter.
3. Jalankan tiga perintah berikut satu per satu. Instalasi awal memerlukan internet.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka http://localhost:8501 atau Local URL yang tertera di terminal. Pertahankan terminal tetap terbuka selama demo. Tekan Ctrl+C untuk menghentikan aplikasi. Untuk sesi berikutnya cukup jalankan perintah terakhir dari folder yang sama. Jika perintah py belum tersedia, pastikan Python 3.12 sudah terpasang dan gunakan python sebagai pengganti py -3.12 setelah mengecek python --version.

## Jalankan di macOS atau Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Masuk ke GitHub dan buat repositori untuk demo, misalnya **ruang-motif-batik**. Salin isi folder Batik ke root repositori. Pastikan **app.py**, **model.py**, **requirements.txt**, **models/**, **data/**, **samples/** dan **.streamlit/config.toml** ikut tersimpan. Semua file models/S1.pt sampai models/S4.pt harus ada sebagai berkas biner asli. Masing-masing sekitar 6 MB. Abaikan folder .venv.
2. Buka https://share.streamlit.io dan masuk menggunakan akun yang memiliki akses ke repositori tersebut. Pilih **Create app**, lalu opsi deploy dari GitHub.
3. Pilih repositori, branch yang memuat kode (misalnya **main**), dan **app.py** sebagai entrypoint. Jika seluruh folder justru terunggah sebagai folder Batik, gunakan **Batik/app.py** sebagai entrypoint dan pindahkan .streamlit/config.toml ke direktori .streamlit pada root repositori untuk menerapkan tema.
4. Buka **Advanced settings**, pilih Python **3.12**, kemudian klik **Deploy**. Aplikasi ini tidak membutuhkan API key. Tunggu hingga instalasi dan startup selesai. Buka URL berakhiran **.streamlit.app** yang diberikan.
5. Uji URL dari browser lain. Pilih contoh Kawung, ganti model ke S3, lalu uji Kontras 0,60. Buka Hasil eksperimen untuk memastikan CSV terbaca. Jika aplikasi dibatasi, pastikan akses penonton demo sudah tersedia.

Panduan resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Alur demo kelas, sekitar dua menit

- **Uji motif, 30 detik.** Mulai dari contoh Kawung dan model awal S4. Tunjukkan label dataset, prediksi, dan distribusi skor lima motif. Contoh bawaan dipilih dari data uji yang dikenali S4 pada kondisi asli agar alur awal mudah diperagakan. Lima contoh ini tidak dipakai untuk menghitung ulang akurasi.
- **Ubah kondisi, 45 detik.** Pilih S3, Kontras, dan ubah faktor dari 0,90 ke 0,60. Buka perbandingan gambar asli. Amati perubahan pola visual dan skor. Label prediksi bisa tetap sama walaupun skor berubah.
- **Gunakan foto sendiri, 15 detik.** Unggah JPG/PNG/WebP. Model hanya mengenal Kawung, Megamendung, Parang, Sekarjagad dan Truntum. Skor softmax untuk satu foto berbeda maknanya dari akurasi pada kumpulan gambar.
- **Hasil eksperimen, 30 detik.** Tunjukkan 28 kombinasi. Pada C0,60, macro-F1 S1 turun 1,10 poin persentase dari kondisi asli, dan S3 turun 0,03 poin. Angka ini dihitung pada 353 gambar yang sama. S4 menjadi default demo berdasarkan validasi. Skenario dengan skor uji tertinggi bergantung pada kondisi.

## Isi dan asal berkas

- **app.py** mengatur antarmuka, unggahan, prediksi, dan tampilan evaluasi.
- **model.py** memuat MobileNetV3-Small dengan lima keluaran dan preprocessing RGB 224 × 224 dengan normalisasi ImageNet. Kecerahan mengalikan intensitas piksel. Kontras mengalikan jarak tiap piksel dari rata-rata kanalnya.
- **models/** berasal dari empat checkpoint paket final proyek sebelumnya. ZIP Project Update tidak berisi bobot. Identitas manifest, CSV evaluasi, arsip prediksi, dan kode pelatihan paket lama cocok dengan Project Update. Tidak ada pelatihan ulang.
- **data/evaluasi.csv** adalah severity_metrics_28.csv dari ZIP Project Update. Nilai yang ditebalkan pada tiap baris adalah maksimum di antara empat skenario.
- **samples/** berisi lima contoh asli data uji. Nama dan hash sumber tercatat di sources.json. Dataset oleh M. T. D. Putra dan M. F. A. Zamzami, Mendeley Data V1, https://doi.org/10.17632/5hp2dg7n3m.1, lisensi CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Pratinjau diperkecil dan tampilan simulasi memodifikasi kecerahan atau kontras.
- **requirements.txt** menetapkan pasangan PyTorch/torchvision CPU untuk Python 3.12. Pemeriksaan inferensi dan UI dilakukan di runtime CPU yang tersedia menggunakan PyTorch 2.15.0, torchvision 0.29.2, dan Streamlit 1.67.0. Instalasi bersih dengan pasangan 2.5.1/0.20.1 serta build pada akun Cloud pengguna belum diuji.

## Jika aplikasi gagal berjalan

- **File model tidak ditemukan** — cocokkan jalur models/S1.pt hingga models/S4.pt dan kapitalisasinya. ZIP harus diekstrak, dan isi repo harus menyertakan keempat berkas.
- **Tidak ada wheel torch yang cocok** — cek bahwa interpreter lokal maupun Python pada Advanced settings Cloud menggunakan 3.12 dan instalasi desktop 64-bit.
- **Import atau instalasi gagal di Cloud** — buka Manage app → Cloud logs, periksa error pertama, serta pastikan requirements.txt tersimpan di direktori app.py. Jika app masih cold-start, tunggu hingga proses startup selesai.
