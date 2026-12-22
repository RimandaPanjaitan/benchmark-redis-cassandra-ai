# Benchmark Performa NoSQL: Apache Cassandra vs. Redis (AI Vector & Workload)

Repositori ini berisi konfigurasi Docker, skrip benchmark, dataset, hasil eksperimen, dan skrip visualisasi untuk membandingkan performa **Apache Cassandra 5.0.9** dan **Redis (Redis server v7.4.7)** pada beban kerja basis data AI (termasuk pencarian vektor berdimensi 384). Proyek ini disusun untuk Tugas Besar Basis Data Lanjut (Kelompok 23, Institut Teknologi Del).

## Anggota Tim & Pembagian Peran
- **Mutiara Y.H. Sianturi** (NIM 12S24045) — Eksperimen, pengujian, dan dokumentasi Apache Cassandra.
- **Rimanda Panjaitan** (NIM 12S24049) — Eksperimen, pengujian, dan dokumentasi Redis.

## Struktur Repositori
- `docker-compose.yml` — Definisi layanan kontainer untuk Cassandra dan Redis (alokasi sumber daya 2 CPU dan 4 GB per kontainer).
- `generate_data.py` — Pembangkit dataset uji (`dataset_ai_100k.jsonl`, 100.000 rekaman dengan vektor 384 dimensi) dan kueri uji (`query_vectors.json`).
- `bench_cassandra.py` — Skrip benchmark Cassandra (3 kali *run*, skema tabel `docs` dengan `vector<float, 384>`, indeks SAI untuk `category` dan vektor, *bulk load* konkurensi 64, *point read*, *filter* kategori, *update*, dan pencarian ANN *top-10*).
- `bench_redis.py` — Skrip benchmark Redis (3 kali *run*, beban kerja pembanding).
- `hasil_cassandra.csv` — Rekap hasil eksperimen Cassandra.
- `hasil_redis.csv` — Rekap hasil eksperimen Redis.
- `plot_charts.py` & `plot_gabungan.py` — Skrip pembuatan grafik perbandingan (`grafik_gabungan_4_12.png`, `grafik_latensi_perbandingan.png`, `grafik_throughput_insert.png`).
- `requirements.txt` — Daftar pustaka Python yang digunakan.

## Spesifikasi Lingkungan Uji
- **Sistem Operasi:** Windows 11 + WSL 2 (limit WSL 2 di Docker Desktop: 3,59 GB; cek spesifikasi CPU/RAM aktual di Task Manager).
- **Docker Desktop:** v4.103.0 (batas 2 CPU dan 4 GB per kontainer).
- **Apache Cassandra:** 5.0.9 (*single-node*, RF=1).
- **Redis:** Redis server v7.4.7 (`jemalloc-5.3.0`).
- **Python (lingkungan Cassandra):** Python 3.13.9 (verifikasi CLI) / `.venv` (Python 3.14.4 di VS Code workspace), dengan `cassandra-driver` 3.30.1, `pyasyncore` 1.0.5, `numpy` 2.5.1, dan `pandas` 3.0.5.

## Langkah Menjalankan

### 1. Menyalakan Kontainer
```powershell
docker compose up -d
docker compose ps
docker exec bench_cassandra nodetool status
```

### 2. Menyiapkan Lingkungan Python
Gunakan *virtual environment* proyek (`.venv`) di VS Code agar Pylance dan *runner* membaca paket yang sesuai:
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Jika menjalankan `cassandra-driver` pada Python 3.12+ yang membutuhkan `asyncore`, pastikan `pyasyncore` terpasang.

### 3. Menyiapkan Dataset (Jika Belum Ada)
```powershell
python generate_data.py
```

### 4. Menjalankan Benchmark
```powershell
python bench_cassandra.py
python bench_redis.py
```
Pastikan metrik penyimpanan dan memori dicatat segera setelah *run* selesai (untuk Cassandra: `nodetool flush`, `nodetool tablestats`, `nodetool info`, `docker stats --no-stream`, dan ukuran direktori data di disk).

### 5. Membuat Grafik Perbandingan
```powershell
python plot_gabungan.py
python plot_charts.py
```

## Catatan Metodologi & Keterbatasan
- Pengujian berjalan pada *single-node* dengan *replication factor* 1 di atas Docker Desktop sehingga belum mencerminkan *throughput* maupun toleransi kesalahan klaster multi-node produksi.
- Ukuran penyimpanan Cassandra (disk/SSTable dan *heap* JVM) tidak setara langsung (*apple-to-apple*) dengan penggunaan memori utama (RAM) Redis.
- Perbedaan teknik pemuatan (misalnya konkurensi pada Cassandra vs *pipeline* pada Redis) perlu dicatat saat menafsirkan selisih waktu *insert*.
- Nilai *recall* ANN tidak dihitung otomatis di CSV bawaan skrip.
