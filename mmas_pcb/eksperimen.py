"""Eksperimen banyak eksekusi (30 run), statistik, perbandingan, dan ekspor.

Setiap eksekusi memakai seed berbeda (bawaan 1 sampai 30) sehingga hasil
dapat direproduksi (subbab 3.4.6).
"""

from __future__ import annotations

import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from mmas_pcb.mmas import MMAS, HasilEksekusi, ParameterMMAS
from mmas_pcb.pembanding import SELISIH_MINIMAL, daftar_pembanding, target_akurasi
from mmas_pcb.impor import impor_berkas
from mmas_pcb.tsplib import InstansTSP, akurasi_persen, gap_persen


@dataclass
class Ringkasan:
    """Statistik dari sekumpulan eksekusi pada satu instans."""

    instans: str
    jumlah_eksekusi: int
    optimum: Optional[int]
    terbaik: int
    terburuk: int
    rata2: float
    simpangan_baku: float
    akurasi_terbaik: Optional[float]
    akurasi_rata2: Optional[float]
    akurasi_terburuk: Optional[float]
    gap_terbaik: Optional[float]
    gap_rata2: Optional[float]
    jumlah_mencapai_optimum: int
    waktu_rata2: float
    waktu_total: float
    iterasi_ditemukan_rata2: float
    # Statistik deskriptif tambahan. Pada TSP, panjang tur minimum = tur terbaik
    # (akurasi tertinggi) dan panjang tur maksimum = tur terburuk.
    median: float = float("nan")
    akurasi_median: Optional[float] = None
    simpangan_baku_akurasi: Optional[float] = None


@dataclass
class BarisPerbandingan:
    algoritma: str
    akurasi: float
    hasil_dilaporkan: str
    sumber: str
    selisih_mmas: float  # akurasi MMAS terbaik - akurasi pembanding (poin persentase)
    mmas_unggul: bool


_SUDAH_PANAS = False


def pemanasan() -> None:
    """Memicu kompilasi Numba sekali per proses sebelum waktu diukur.

    Tanpa langkah ini, eksekusi pertama ikut menanggung waktu kompilasi atau
    pemuatan cache Numba sehingga waktu komputasinya tampak lebih lama.
    """
    global _SUDAH_PANAS
    if _SUDAH_PANAS:
        return
    from mmas_pcb.tsplib import buat_instans

    rng = np.random.default_rng(0)
    kecil = buat_instans("pemanasan", rng.uniform(0, 10, (12, 2)), "mm")
    for dua_opt in (True, False):
        MMAS(kecil, ParameterMMAS(iterasi_maks=2, pakai_2opt=dua_opt)).jalankan(0)
    _SUDAH_PANAS = True


def _jalankan_satu(args: tuple) -> HasilEksekusi:
    path, parameter, seed = args
    pemanasan()
    instans = impor_berkas(path)
    return MMAS(instans, parameter).jalankan(seed)


def jalankan_eksperimen(
    path_tsp: str | Path,
    parameter: ParameterMMAS,
    seeds: Sequence[int] = tuple(range(1, 31)),
    proses: int = 1,
    kabar: Optional[Callable[[HasilEksekusi, int, int], None]] = None,
    hentikan: Optional[Callable[[], bool]] = None,
) -> List[HasilEksekusi]:
    """Menjalankan MMAS untuk setiap seed.

    proses > 1 menjalankan beberapa eksekusi sekaligus di proses terpisah.
    Hasil setiap seed tetap sama karena seed diatur di dalam setiap eksekusi.
    kabar(hasil, selesai, total) dipanggil setiap satu eksekusi selesai.
    """
    hasil: List[HasilEksekusi] = []
    total = len(seeds)
    if proses <= 1:
        pemanasan()
        instans = impor_berkas(path_tsp)
        algoritma = MMAS(instans, parameter)
        for s in seeds:
            if hentikan is not None and hentikan():
                break
            r = algoritma.jalankan(s, hentikan=hentikan)
            hasil.append(r)
            if kabar is not None:
                kabar(r, len(hasil), total)
    else:
        with ProcessPoolExecutor(max_workers=proses) as ex:
            futures = [
                ex.submit(_jalankan_satu, (str(path_tsp), parameter, s)) for s in seeds
            ]
            for fut in as_completed(futures):
                r = fut.result()
                hasil.append(r)
                if kabar is not None:
                    kabar(r, len(hasil), total)
                if hentikan is not None and hentikan():
                    for f in futures:
                        f.cancel()
                    break
    hasil.sort(key=lambda r: r.seed)
    return hasil


def hitung_ringkasan(hasil: Sequence[HasilEksekusi]) -> Ringkasan:
    if not hasil:
        raise ValueError("Belum ada hasil eksekusi.")
    panjang = np.array([r.panjang_terbaik for r in hasil], dtype=np.float64)
    optimum = hasil[0].optimum
    sd = float(panjang.std(ddof=1)) if len(panjang) > 1 else 0.0
    if optimum is not None:
        akurasi = np.array([akurasi_persen(x, optimum) for x in panjang])
        gap = np.array([gap_persen(x, optimum) for x in panjang])
        ak_best, ak_mean, ak_worst = (
            float(akurasi.max()),
            float(akurasi.mean()),
            float(akurasi.min()),
        )
        g_best, g_mean = float(gap.min()), float(gap.mean())
        ak_med = float(np.median(akurasi))
        ak_sd = float(akurasi.std(ddof=1)) if len(akurasi) > 1 else 0.0
        capai = int((panjang <= optimum).sum())
    else:
        ak_best = ak_mean = ak_worst = g_best = g_mean = None  # type: ignore[assignment]
        ak_med = ak_sd = None  # type: ignore[assignment]
        capai = 0
    waktu = np.array([r.waktu_detik for r in hasil])
    return Ringkasan(
        instans=hasil[0].nama_instans,
        jumlah_eksekusi=len(hasil),
        optimum=optimum,
        terbaik=int(panjang.min()),
        terburuk=int(panjang.max()),
        rata2=float(panjang.mean()),
        simpangan_baku=sd,
        akurasi_terbaik=ak_best,
        akurasi_rata2=ak_mean,
        akurasi_terburuk=ak_worst,
        gap_terbaik=g_best,
        gap_rata2=g_mean,
        jumlah_mencapai_optimum=capai,
        waktu_rata2=float(waktu.mean()),
        waktu_total=float(waktu.sum()),
        iterasi_ditemukan_rata2=float(np.mean([r.iterasi_ditemukan for r in hasil])),
        median=float(np.median(panjang)),
        akurasi_median=ak_med,
        simpangan_baku_akurasi=ak_sd,
    )


def bandingkan(ringkasan: Ringkasan) -> List[BarisPerbandingan]:
    """Membandingkan akurasi terbaik MMAS dengan pembanding dari literatur."""
    baris: List[BarisPerbandingan] = []
    if ringkasan.akurasi_terbaik is None:
        return baris
    for p in daftar_pembanding(ringkasan.instans):
        selisih = ringkasan.akurasi_terbaik - p.akurasi
        baris.append(
            BarisPerbandingan(
                algoritma=p.algoritma,
                akurasi=p.akurasi,
                hasil_dilaporkan=p.hasil_dilaporkan,
                sumber=p.sumber,
                selisih_mmas=selisih,
                mmas_unggul=selisih >= SELISIH_MINIMAL - 1e-9,
            )
        )
    return baris


def lulus_kriteria(ringkasan: Ringkasan) -> Optional[bool]:
    """True jika akurasi terbaik >= akurasi pembanding terbaik + 0,05."""
    target = target_akurasi(ringkasan.instans)
    if target is None or ringkasan.akurasi_terbaik is None:
        return None
    return ringkasan.akurasi_terbaik >= target - 1e-9


def simpan_hasil(
    hasil: Sequence[HasilEksekusi],
    folder: str | Path,
    instans: Optional[InstansTSP] = None,
    simpan_gambar: bool = True,
) -> Dict[str, Path]:
    """Menyimpan seluruh keluaran eksperimen ke folder.

    Berkas: hasil_per_run.csv, konvergensi.csv, ringkasan.csv,
    perbandingan.csv, parameter.json, tur_terbaik.csv, ringkasan.xlsx
    (bila openpyxl tersedia), serta grafik PNG.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keluaran: Dict[str, Path] = {}
    rk = hitung_ringkasan(hasil)
    banding = bandingkan(rk)

    # 1. Hasil per run
    p = folder / "hasil_per_run.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "seed",
                "panjang_tur",
                "gap_persen",
                "akurasi_persen",
                "iterasi_ditemukan",
                "iterasi_dijalankan",
                "waktu_detik",
            ]
        )
        for i, r in enumerate(hasil, 1):
            w.writerow(
                [
                    i,
                    r.seed,
                    r.panjang_terbaik,
                    _r(r.gap),
                    _r(r.akurasi),
                    r.iterasi_ditemukan,
                    r.iterasi_dijalankan,
                    round(r.waktu_detik, 3),
                ]
            )
    keluaran["hasil_per_run"] = p

    # 2. Konvergensi (panjang terbaik sejauh ini per iterasi, per run)
    p = folder / "konvergensi.csv"
    panjang_maks = max(len(r.riwayat_terbaik) for r in hasil)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iterasi"] + [f"seed_{r.seed}" for r in hasil])
        for t in range(panjang_maks):
            w.writerow(
                [t + 1]
                + [
                    (
                        r.riwayat_terbaik[t]
                        if t < len(r.riwayat_terbaik)
                        else r.riwayat_terbaik[-1]
                    )
                    for r in hasil
                ]
            )
    keluaran["konvergensi"] = p

    # 3. Ringkasan
    p = folder / "ringkasan.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ukuran", "nilai"])
        for k, v in asdict(rk).items():
            w.writerow([k, _r(v) if isinstance(v, float) else v])
        w.writerow(["target_akurasi", _r(target_akurasi(rk.instans))])
        w.writerow(["lulus_kriteria", lulus_kriteria(rk)])
    keluaran["ringkasan"] = p

    # 4. Perbandingan
    p = folder / "perbandingan.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "algoritma",
                "hasil_dilaporkan",
                "akurasi_persen",
                "sumber",
                "selisih_mmas_poin",
                "mmas_unggul",
            ]
        )
        w.writerow(
            [
                "MMAS + 2-Opt (penelitian ini)",
                f"Panjang tur {rk.terbaik}",
                _r(rk.akurasi_terbaik),
                "-",
                "-",
                "-",
            ]
        )
        for b in banding:
            w.writerow(
                [
                    b.algoritma,
                    b.hasil_dilaporkan,
                    _r(b.akurasi),
                    b.sumber,
                    _r(b.selisih_mmas),
                    b.mmas_unggul,
                ]
            )
    keluaran["perbandingan"] = p

    # 5. Parameter dan tur terbaik
    p = folder / "parameter.json"
    p.write_text(
        json.dumps(
            {
                "instans": rk.instans,
                "seeds": [r.seed for r in hasil],
                "parameter": hasil[0].parameter,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    keluaran["parameter"] = p
    terbaik = min(hasil, key=lambda r: r.panjang_terbaik)
    p = folder / "tur_terbaik.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["urutan", "nomor_titik_tsplib"])
        for i, c in enumerate(terbaik.tur_terbaik, 1):
            w.writerow([i, int(c) + 1])
    keluaran["tur_terbaik"] = p

    # 6. Excel (opsional)
    try:
        keluaran["excel"] = _simpan_excel(hasil, rk, banding, folder / "ringkasan.xlsx")
    except ImportError:
        pass

    # 7. Grafik (gaya cetak: latar putih, huruf serif, 300 dpi)
    if simpan_gambar:
        keluaran.update(simpan_grafik(hasil, folder, instans))
    return keluaran


def simpan_grafik(
    hasil: Sequence[HasilEksekusi],
    folder: str | Path,
    instans: Optional[InstansTSP] = None,
) -> Dict[str, Path]:
    """Menyimpan seluruh grafik eksperimen sebagai PNG siap cetak.

    konvergensi.png             rata-rata konvergensi seluruh run
    konvergensi_run_terbaik.png terbaik iterasi dan terbaik sejauh ini (run terbaik)
    sebaran_akurasi.png         boxplot akurasi atau panjang tur setiap run
    perbandingan.png            akurasi terhadap pembanding (bila ada)
    rute_terbaik.png            rute pengeboran terbaik
    sebaran_lubang.png          posisi lubang bor (untuk deskripsi data)
    banding_urutan.png          urutan asli, nearest neighbour, dan MMAS + 2-Opt
    """
    from mmas_pcb import grafik
    from mmas_pcb.inti import tur_nearest_neighbour

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keluaran: Dict[str, Path] = {}
    rk = hitung_ringkasan(hasil)
    terbaik = min(hasil, key=lambda r: r.panjang_terbaik)
    varian = grafik.nama_varian(hasil)
    with grafik.gaya_laporan():
        gambar = {
            "konvergensi.png": grafik.gambar_konvergensi_eksperimen(hasil),
            "konvergensi_run_terbaik.png": grafik.gambar_konvergensi(terbaik),
            "sebaran_akurasi.png": grafik.gambar_sebaran(hasil),
        }
        if daftar_pembanding(rk.instans):
            gambar["perbandingan.png"] = grafik.gambar_perbandingan(rk, label=varian)
        else:
            # Hapus grafik lama dari versi yang masih memiliki pembanding
            (folder / "perbandingan.png").unlink(missing_ok=True)
        if instans is not None:
            gambar["rute_terbaik.png"] = grafik.gambar_rute(
                instans, terbaik.tur_terbaik, terbaik.panjang_terbaik
            )
            gambar["sebaran_lubang.png"] = grafik.gambar_titik(instans)
            asli = np.arange(instans.dimensi)
            nn = tur_nearest_neighbour(instans.jarak, 0)
            nama = ["Urutan asli", "Nearest neighbour", varian]
            panjang = [
                instans.panjang_dalam_satuan(_panjang(instans, asli)),
                instans.panjang_dalam_satuan(_panjang(instans, nn)),
                instans.panjang_dalam_satuan(terbaik.panjang_terbaik),
            ]
            gambar["banding_urutan.png"] = grafik.gambar_banding_rute(
                nama,
                panjang,
                instans.satuan,
                judul=f"Panjang lintasan mata bor pada {instans.nama}",
            )
        for nama_berkas, fig in gambar.items():
            path = folder / nama_berkas
            fig.savefig(path, dpi=grafik.DPI_LAPORAN, bbox_inches="tight")
            keluaran[nama_berkas] = path
    return keluaran


def _panjang(instans: InstansTSP, tur: np.ndarray) -> int:
    t = np.asarray(tur)
    return int(instans.jarak[t, np.roll(t, -1)].sum())


def _r(x: Optional[float], d: int = 4) -> object:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return round(x, d)


def _simpan_excel(hasil, rk: Ringkasan, banding, path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    tebal = Font(bold=True)
    isi = PatternFill("solid", fgColor="D9D9D9")

    def kepala(ws, judul):
        ws.append(judul)
        for c in ws[ws.max_row]:
            c.font = tebal
            c.fill = isi

    ws = wb.active
    ws.title = "Hasil per Run"
    kepala(
        ws,
        [
            "Run",
            "Seed",
            "Panjang Tur",
            "Gap (%)",
            "Akurasi (%)",
            "Iterasi Ditemukan",
            "Waktu (detik)",
        ],
    )
    for i, r in enumerate(hasil, 1):
        ws.append(
            [
                i,
                r.seed,
                r.panjang_terbaik,
                _r(r.gap),
                _r(r.akurasi),
                r.iterasi_ditemukan,
                round(r.waktu_detik, 2),
            ]
        )
    ws2 = wb.create_sheet("Ringkasan")
    kepala(ws2, ["Ukuran", "Nilai"])
    for k, v in asdict(rk).items():
        ws2.append([k, _r(v) if isinstance(v, float) else v])
    ws3 = wb.create_sheet("Perbandingan")
    kepala(
        ws3,
        [
            "Algoritma",
            "Hasil Dilaporkan",
            "Akurasi (%)",
            "Sumber",
            "Selisih MMAS (poin)",
            "MMAS Unggul",
        ],
    )
    ws3.append(
        [
            "MMAS + 2-Opt",
            f"Panjang tur {rk.terbaik}",
            _r(rk.akurasi_terbaik),
            "Penelitian ini",
            "",
            "",
        ]
    )
    for b in banding:
        ws3.append(
            [
                b.algoritma,
                b.hasil_dilaporkan,
                _r(b.akurasi),
                b.sumber,
                _r(b.selisih_mmas),
                "Ya" if b.mmas_unggul else "Tidak",
            ]
        )
    for w in (ws, ws2, ws3):
        for kol in w.columns:
            w.column_dimensions[kol[0].column_letter].width = max(
                12, max(len(str(c.value or "")) for c in kol) + 2
            )
    wb.save(path)
    return path


def jumlah_cpu() -> int:
    return max(1, os.cpu_count() or 1)
