# PCB Drill Optimizer: MMAS + 2-Opt (versi VS Code)

Perangkat lunak skripsi **"Optimisasi Jalur Terpendek pada Pengeboran Printed Circuit Board (PCB)
Menggunakan Algoritma MAX-MIN Ant System (MMAS) Terintegrasi 2-Opt"**.

## Persiapan

1. Pasang **Python 3.10 atau lebih baru** dan **VS Code**.
2. Di VS Code, pasang ekstensi **Python** dan **Jupyter** (VS Code akan menawarkannya otomatis
   karena tercantum di `.vscode/extensions.json`).
3. Buka folder proyek ini di VS Code, lalu buka terminal (`Ctrl + ``) dan jalankan:

```bash
pip install -r requirements.txt
```

## Menjalankan

1. Buka `skripsi_mmas_pcb.ipynb`.
2. Pilih _kernel_ Python di kanan atas.
3. Klik **Run All**.

Di sel pengaturan (bagian 1), `MODE = "penuh"` menjalankan 30 eksekusi dengan 1.000 iterasi sesuai
rancangan penelitian. `MODE = "cepat"` hanya untuk mencoba alur (5 eksekusi, 200 iterasi).

Hasil disimpan di folder `hasil/`. Bila notebook dijalankan lagi dengan parameter dan _seed_ yang
sama, hasil dimuat dari folder tersebut, jadi angkanya tetap sama dan tidak perlu menunggu.
Ubah `ULANG = True` untuk memaksa eksekusi ulang.

| Bagian notebook     | Isi                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| 1. Pengaturan       | Mode, jumlah eksekusi, proses paralel, spesifikasi laptop                                              |
| 2. Dataset          | Tabel instans dan sebaran lubang                                                                       |
| 3. Parameter        | Tabel parameter MMAS                                                                                   |
| 4. Demonstrasi      | Satu eksekusi (konvergensi, rute) dan efek 2-Opt pada satu tur semut                                   |
| 5. Eksperimen       | 30 eksekusi per dataset, tabel per run                                                                 |
| 6. Verifikasi       | Tur optimal resmi pcb442 = 50.778, validitas semua rute                                                |
| 7. Ringkasan        | Statistik, uji konsistensi pcb1173 dan pcb3038, boxplot, konvergensi, skalabilitas waktu, rute terbaik |
| 8. Perbandingan     | pcb442 terhadap GA, SA, ACO (Halim and Ismail, 2019); kekuatan perbandingan; uji Wilcoxon dan IK 95%   |
| 9. Ablasi           | MMAS dengan dan tanpa 2-Opt, uji Mann-Whitney dan ukuran efek A12                                      |
| 10. Sensitivitas    | Pengaruh ρ, β, m, dan α terhadap akurasi                                                               |
| 11. Simulasi        | Tabel waktu mesin dan animasi mata bor                                                                 |
| 12. Rute            | Simpan dan muat rute `.json`, ekspor G-code, Excellon, CSV                                             |
| 13. Papan sendiri   | Impor CSV atau Excellon dari KiCad/EasyEDA                                                             |
| 14. Rekap           | `hasil/rekap/rekap.xlsx` dan grafik rekap                                                              |
| 15. Waktu inferensi | Waktu per eksekusi, waktu sampai tur terbaik, kompleksitas algoritma, eksponen empiris                 |
| 16. Layout lain     | Sembilan instans pengeboran TSPLIB tambahan, tiga untuk setiap instans utama                           |
| 17. PCB modern      | ESP32-EVB, LPDDR4 Test Board, RDIMM DDR5 Tester                                                        |

Perkiraan waktu mode penuh di laptop 4 inti: pcb442 dan pcb1173 beberapa menit, pcb3038 sekitar
20 sampai 40 menit, analisis sensitivitas sekitar 10 sampai 20 menit, dan 12 dataset tambahan pada bagian 16 dan 17
sekitar 1 sampai 2 jam. Cukup sekali, karena setelah
itu semua hasil dimuat dari folder `hasil/`.

## Eksperimen panjang lewat terminal

Eksperimen pcb3038 memakan waktu lama. Eksperimen dapat dijalankan dari terminal VS Code, lalu
notebook cukup memuat hasilnya (parameter bawaan CLI sama dengan notebook mode penuh):

```bash
python -m mmas_pcb.cli data/pcb3038.tsp --run 30 --proses 4
python -m mmas_pcb.cli data/pcb442.tsp --run 30 --proses 4 --tanpa-2opt
python -m mmas_pcb.rekap hasil/pcb442 hasil/pcb1173 hasil/pcb3038 hasil/pcb442_tanpa2opt
```

## Berkas hasil per dataset

| Berkas                            | Isi                                            |
| --------------------------------- | ---------------------------------------------- |
| `hasil_per_run.csv`               | Satu baris per eksekusi                        |
| `ringkasan.csv`, `ringkasan.xlsx` | Statistik, perbandingan, status kriteria       |
| `konvergensi.csv`                 | Panjang tur terbaik per iterasi setiap seed    |
| `tur_terbaik.csv`                 | Urutan lubang tur terbaik                      |
| `parameter.json`                  | Parameter dan seed                             |
| `*.png`                           | Tujuh grafik siap cetak (latar putih, 300 dpi) |

## Parameter bawaan (Tabel III-3)

m = 25, α = 1, β = 2, ρ = 0,8 (persistensi), τmin = τmax/(2n), daftar kandidat 20, iterasi maksimum
1.000, mengikuti MMAS dengan pencarian lokal pada Stützle and Hoos (2000).

## Struktur kode

| Modul                            | Fungsi                                                                                | Rujukan                                |
| -------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------- |
| `skripsi_mmas_pcb.ipynb`         | Notebook utama: penyajian data dan visual                                             | Bab IV, Bab V                          |
| `mmas_pcb/tsplib.py`             | Membaca .tsp, jarak EUC_2D, gap, akurasi                                              | Pers. (II-1), (II-2), (II-13), (II-14) |
| `mmas_pcb/inti.py`               | Konstruksi tur, 2-Opt, pembaruan feromon (Numba)                                      | Pers. (II-3) s.d. (II-11)              |
| `mmas_pcb/mmas.py`               | Alur MMAS, batas feromon                                                              | Algoritma II-1                         |
| `mmas_pcb/pembanding.py`         | Nilai pembanding pcb442 dan target akurasi; daftar instans uji konsistensi            | Tabel III-2                            |
| `mmas_pcb/eksperimen.py`         | 30 eksekusi, statistik, ekspor laporan                                                | Subbab 3.4.6                           |
| `mmas_pcb/sajian.py`             | Tabel, muat hasil tersimpan, simulasi dan animasi untuk notebook                      |                                        |
| `mmas_pcb/analisis.py`           | Verifikasi, uji statistik, sensitivitas, skalabilitas, efek 2-Opt, spesifikasi laptop | Bab IV, Bab V                          |
| `mmas_pcb/grafik.py`             | Semua grafik                                                                          |                                        |
| `mmas_pcb/impor.py`, `proyek.py` | Impor CSV/Excellon, simpan/muat rute, ekspor G-code                                   |                                        |
| `mmas_pcb/cli.py`, `rekap.py`    | Eksperimen dan rekap lewat terminal                                                   |                                        |
| `tools/ekstrak_kicad.py`         | Skrip lepas (di luar paket `mmas_pcb`): koordinat lubang dari berkas KiCad ke CSV     | Subbab 3.3                             |

## Mengambil koordinat lubang dari berkas KiCad

Tiga data PCB modern di folder `data` dibuat dengan skrip `tools/ekstrak_kicad.py`. Skrip ini
membaca berkas `.kicad_pcb`, mengambil setiap _via_, pad _through-hole_, dan lubang tanpa lapisan
tembaga, memutar pad sesuai sudut footprint, membuang lubang berposisi sama, lalu menyimpan
kolom `x`, `y`, dan `d` dalam milimeter. Hanya memakai pustaka standar Python.

```
python tools/ekstrak_kicad.py ESP32-EVB_Rev_L.kicad_pcb data/esp32_evb.csv
python tools/ekstrak_kicad.py lpddr4-test-board.kicad_pcb data/lpddr4_test_board.csv
python tools/ekstrak_kicad.py data-center-rdimm-ddr5-tester.kicad_pcb data/rdimm_ddr5_tester.csv
```

Berkas `.kicad_pcb` diunduh dari repositori yang tercantum di `NOTICE.md`
(ESP32-EVB: folder `HARDWARE/REV-L`). Dengan berkas revisi yang sama, keluarannya identik dengan
berkas CSV di folder `data`. CSV hasil skrip ini juga bisa dibaca di bagian 13 notebook (Papan sendiri).

## Catatan keselamatan G-code

Nilai bawaan G-code (Z aman, kedalaman, laju turun, putaran) bersifat umum. Sesuaikan dengan
mesin CNC dan ketebalan PCB, dan uji dulu di simulator G-code sebelum dipakai di mesin.

## Pengujian

```bash
pytest
mypy mmas_pcb --ignore-missing-imports
```

Lihat `NOTICE.md` untuk kredit data uji dan pustaka yang dipakai.

## Lisensi

Kode program dirilis dengan lisensi MIT (lihat `LICENSE`). Berkas di folder `data` tetap mengikuti
lisensi sumber aslinya, dan folder `hasil` berisi keluaran eksperimen yang dilaporkan pada skripsi.
Rinciannya ada di `NOTICE.md`.
