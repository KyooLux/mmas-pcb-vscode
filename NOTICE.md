# Kredit dan Atribusi

Seluruh kode di repositori ini (algoritma MAX-MIN Ant System, 2-Opt, eksperimen, grafik,
simulasi, notebook, impor/ekspor) ditulis untuk skripsi "Optimisasi Jalur Terpendek pada
Pengeboran Printed Circuit Board (PCB) Menggunakan MAX-MIN Ant System Terintegrasi 2-Opt".
Kode tersebut dirilis dengan lisensi MIT (lihat `LICENSE`).

Pengakuan atas sumber yang dipakai atau menjadi inspirasi:

* **Keluaran eksperimen.** Folder `hasil/` berisi hasil 30 eksekusi setiap instans yang dilaporkan
  pada Bab V skripsi (dijalankan pada laptop penelitian), termasuk `hasil_per_run.csv` per instans.
* **Data uji.** `data/pcb442.tsp`, `data/pcb1173.tsp`, dan `data/pcb3038.tsp` berasal dari pustaka
  TSPLIB (Reinelt, 1995), instans masalah pengeboran dari Grötschel, Jünger, dan Reinelt. `data/pcb442.opt.tour` adalah tur
  optimal resmi pcb442 dari TSPLIB, dipakai untuk memverifikasi perhitungan jarak.
* **Data uji tambahan (layout lain).** `data/fl417.tsp`, `data/d493.tsp`, `data/u574.tsp`,
  `data/u1060.tsp`, `data/d1291.tsp`, `data/fl1400.tsp`, `data/u2152.tsp`, `data/u2319.tsp`, dan
  `data/fl3795.tsp` juga berasal dari TSPLIB (Reinelt, 1995) dan tercatat sebagai *drilling problem*
  (Reinelt). Nilai optimum diambil dari halaman TSP-BEST TSPLIB.
* **Data uji tambahan (PCB modern).** Koordinat lubang pada `data/esp32_evb.csv`,
  `data/lpddr4_test_board.csv`, dan `data/rdimm_ddr5_tester.csv` diambil dari berkas `.kicad_pcb`
  proyek perangkat keras sumber terbuka berlisensi Apache-2.0:
  ESP32-EVB revisi L karya Olimex (https://github.com/OLIMEX/ESP32-EVB, berkas
  `HARDWARE/REV-L/ESP32-EVB_Rev_L.kicad_pcb`, commit `a3ec2f4`),
  LPDDR4 Test Board karya Antmicro (https://github.com/antmicro/lpddr4-test-board, berkas
  `lpddr4-test-board.kicad_pcb`, commit `5c8b5d3`), dan
  RDIMM DDR5 Tester karya Antmicro (https://github.com/antmicro/rdimm-ddr5-tester, berkas
  `data-center-rdimm-ddr5-tester.kicad_pcb`, commit `85de45c`).
  Yang diambil hanya posisi dan diameter pad *through-hole*, lubang tanpa lapisan tembaga, dan *via*;
  koordinat digeser ke titik (0, 0) dan sumbu y dibalik agar papan tampak dari atas.
  Ekstraksi dilakukan dengan `tools/ekstrak_kicad.py` (lihat README). Berkas desain aslinya tidak
  disertakan; unduh dari repositori di atas.
* **Inspirasi tata letak proyek.** Pemakaian pytest, mypy, pre-commit, dan GitHub Actions pada
  tahap awal pengembangan meniru kebiasaan proyek sumber terbuka `aco_routing` karya
  Hasnain Roopawalla (lisensi MIT). Tidak ada baris kode dari proyek tersebut yang dipakai,
  karena algoritma, struktur data, dan masalah yang diselesaikan berbeda (ACO untuk rute pada
  graf berarah versus MMAS + 2-Opt untuk TSP simetris).
* **Pustaka pihak ketiga.** NumPy, Numba, Matplotlib, pandas, SciPy, psutil, Jinja2, openpyxl, dan IPython/Jupyter, masing-masing
  dengan lisensinya sendiri.
