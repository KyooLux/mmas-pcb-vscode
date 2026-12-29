"""Analisis tambahan untuk memperkuat hasil penelitian.

* Verifikasi kebenaran program (tur optimal resmi TSPLIB, validitas rute)
* Kekuatan perbandingan: akurasi terbaik, rata-rata, dan terburuk terhadap pembanding
* Uji konsistensi: keseragaman hasil 30 eksekusi pada setiap instans
* Uji statistik: interval kepercayaan 95%, uji Wilcoxon satu sampel, uji Mann-Whitney
* Analisis sensitivitas parameter MMAS
* Skalabilitas waktu komputasi terhadap jumlah lubang
* Efek 2-Opt pada satu tur semut (jumlah persilangan sebelum dan sesudah)
* Spesifikasi lingkungan eksperimen
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from mmas_pcb import grafik, inti
from mmas_pcb.eksperimen import hitung_ringkasan
from mmas_pcb.format_id import angka
from mmas_pcb.mmas import MMAS, HasilEksekusi, ParameterMMAS
from mmas_pcb.pembanding import SELISIH_MINIMAL, daftar_pembanding, target_akurasi
from mmas_pcb.tsplib import InstansTSP, nint, tur_valid


# ================================================================ lingkungan
def _nama_cpu() -> str:
    nama = platform.processor() or ""
    if sys.platform.startswith("linux"):
        try:
            for baris in Path("/proc/cpuinfo").read_text().splitlines():
                if baris.lower().startswith("model name"):
                    return baris.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            import subprocess

            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            import winreg

            kunci = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(kunci, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return nama or "-"


def _ram_gb() -> Optional[float]:
    try:
        import psutil

        return psutil.virtual_memory().total / 1024**3
    except Exception:  # noqa: BLE001
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
        except (ValueError, OSError, AttributeError):
            return None


def info_lingkungan() -> Dict[str, str]:
    """Spesifikasi perangkat keras dan perangkat lunak (untuk Tabel III-4)."""
    import matplotlib
    import numba

    ram = _ram_gb()
    try:
        import pandas
        import scipy

        versi_lain = f"pandas {pandas.__version__}, SciPy {scipy.__version__}"
    except ImportError:
        versi_lain = "-"
    return {
        "Prosesor": _nama_cpu(),
        "Jumlah inti logis": str(os.cpu_count() or "-"),
        "Memori (RAM)": "-" if ram is None else f"{angka(ram, 1)} GB",
        "Sistem operasi": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "Python": platform.python_version(),
        "Pustaka": (
            f"NumPy {np.__version__}, Numba {numba.__version__}, "
            f"Matplotlib {matplotlib.__version__}, {versi_lain}"
        ),
    }


def simpan_lingkungan(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(info_lingkungan(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


# ================================================================= verifikasi
def baca_tur_opt(path: str | Path) -> np.ndarray:
    """Membaca berkas .opt.tour TSPLIB (nomor titik mulai dari 1)."""
    tur: List[int] = []
    aktif = False
    for baris in Path(path).read_text(encoding="utf-8").splitlines():
        b = baris.strip()
        if b.upper() == "TOUR_SECTION":
            aktif = True
            continue
        if not aktif:
            continue
        for x in b.split():
            v = int(x)
            if v == -1:
                return np.array(tur, dtype=np.int64)
            tur.append(v - 1)
    return np.array(tur, dtype=np.int64)


def verifikasi_program(
    instans: InstansTSP,
    path_tur_opt: Optional[str | Path],
    hasil: Optional[Sequence[HasilEksekusi]] = None,
) -> pd.DataFrame:
    """Daftar pemeriksaan kebenaran program beserta statusnya."""
    baris = []

    def cek(nama: str, harapan: str, hasil_cek: str, lulus: bool) -> None:
        baris.append(
            {
                "Pemeriksaan": nama,
                "Hasil yang diharapkan": harapan,
                "Hasil program": hasil_cek,
                "Status": "LULUS" if lulus else "GAGAL",
            }
        )

    # 1. contoh perhitungan jarak EUC_2D secara manual
    a, b = instans.koordinat[0], instans.koordinat[1]
    manual = int(nint(np.asarray(np.hypot(*(a - b)))))
    cek(
        "Jarak EUC_2D titik 1 ke 2",
        f"nint(√(({a[0]:g}−{b[0]:g})² + ({a[1]:g}−{b[1]:g})²)) = {manual}",
        str(int(instans.jarak[0, 1])),
        int(instans.jarak[0, 1]) == manual,
    )
    # 2. simetri dan diagonal
    simetris = bool(np.array_equal(instans.jarak, instans.jarak.T))
    cek("Matriks jarak simetris (sTSP)", "d(i,j) = d(j,i)", str(simetris), simetris)
    nol = bool(np.all(np.diag(instans.jarak) == 0))
    cek("Jarak titik ke dirinya sendiri", "0", "0" if nol else "bukan 0", nol)
    # 3. tur optimal resmi TSPLIB
    if path_tur_opt is not None and Path(path_tur_opt).exists():
        opt = baca_tur_opt(path_tur_opt)
        panjang = int(instans.jarak[opt, np.roll(opt, -1)].sum())
        cek(
            f"Panjang tur optimal resmi {instans.nama}",
            angka(instans.optimum or 0),
            angka(panjang),
            panjang == instans.optimum,
        )
    # 4. rute hasil MMAS
    if hasil:
        valid = all(
            tur_valid(r.tur_terbaik, instans.dimensi)
            for r in hasil
            if len(r.tur_terbaik)
        )
        cek(
            "Setiap rute mengunjungi semua lubang tepat sekali",
            f"permutasi {instans.dimensi} lubang",
            "valid" if valid else "tidak valid",
            valid,
        )
        cocok = all(
            int(instans.jarak[r.tur_terbaik, np.roll(r.tur_terbaik, -1)].sum())
            == r.panjang_terbaik
            for r in hasil
            if len(r.tur_terbaik)
        )
        cek(
            "Panjang yang dilaporkan sama dengan hitung ulang",
            "sama",
            "sama" if cocok else "berbeda",
            cocok,
        )
        tidak_kurang = all(
            instans.optimum is None or r.panjang_terbaik >= instans.optimum
            for r in hasil
        )
        cek(
            "Tidak ada tur lebih pendek dari optimum",
            f"≥ {angka(instans.optimum or 0)}",
            "terpenuhi" if tidak_kurang else "dilanggar",
            tidak_kurang,
        )
    return pd.DataFrame(baris)


# ====================================================== kekuatan perbandingan
def tabel_kekuatan(kelompok: Mapping[str, Sequence[HasilEksekusi]]) -> pd.DataFrame:
    """Akurasi terbaik, rata-rata, dan terburuk MMAS terhadap pembanding terbaik.

    Hasil terbaik MMAS berasal dari 30 eksekusi, sedangkan sumber pembanding
    memakai jumlah percobaan yang berbeda. Bila akurasi rata-rata dan terburuk
    pun melampaui target, kesimpulan tidak bergantung pada jumlah eksekusi.
    """
    baris = []
    for nama, hasil in kelompok.items():
        daftar = daftar_pembanding(nama)
        if not daftar:
            continue
        rk = hitung_ringkasan(hasil)
        terbaik_pb = max(daftar, key=lambda p: p.akurasi)
        target = target_akurasi(nama) or 0.0
        for label, nilai in (
            ("Terbaik", rk.akurasi_terbaik),
            ("Median", rk.akurasi_median),
            ("Rata-rata", rk.akurasi_rata2),
            ("Terburuk", rk.akurasi_terburuk),
        ):
            v = float(nilai or 0.0)
            baris.append(
                {
                    "Instans": nama,
                    "Ukuran MMAS + 2-Opt": label,
                    "Akurasi MMAS (%)": v,
                    "Pembanding terbaik": f"{terbaik_pb.algoritma} ({angka(terbaik_pb.akurasi, 2)}%)",
                    "Target (%)": target,
                    "Selisih (poin)": v - terbaik_pb.akurasi,
                    "Melampaui target": "Ya" if v >= target - 1e-9 else "Tidak",
                }
            )
    return pd.DataFrame(baris)


# ============================================================= uji statistik
def format_p(p: float) -> str:
    """p-value dalam format Indonesia; nilai sangat kecil ditulis < 0,001."""
    return "< 0,001" if p < 0.001 else angka(p, 4)


def _akurasi(hasil: Sequence[HasilEksekusi]) -> np.ndarray:
    return np.array([r.akurasi for r in hasil if r.akurasi is not None], dtype=float)


def interval_kepercayaan(x: np.ndarray, tingkat: float = 0.95) -> Tuple[float, float]:
    from scipy import stats

    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    se = stats.sem(x)
    if se == 0:
        return float(x.mean()), float(x.mean())
    lo, hi = stats.t.interval(tingkat, len(x) - 1, loc=x.mean(), scale=se)
    return float(lo), float(hi)


def tabel_konsistensi(
    kelompok: Mapping[str, Sequence[HasilEksekusi]],
) -> pd.DataFrame:
    """Uji konsistensi hasil 30 eksekusi pada setiap instans.

    Konsistensi dinilai dari seberapa seragam hasil antareksekusi dengan seed
    berbeda: koefisien variasi panjang tur (simpangan baku dibagi rata-rata),
    interval kepercayaan 95% untuk rata-rata akurasi, rentang akurasi (terbaik
    dikurangi terburuk), dan galat rata-rata terhadap optimum. pcb1173 dan
    pcb3038 tidak memiliki pembanding, sehingga tabel ini menjadi alat ukur
    utama untuk kedua instans tersebut; pcb442 ikut ditampilkan sebagai acuan.
    """
    baris = []
    for nama, hasil in kelompok.items():
        x = _akurasi(hasil)
        if x.size == 0:
            continue
        rk = hitung_ringkasan(hasil)
        lo, hi = interval_kepercayaan(x)
        baris.append(
            {
                "Instans": nama,
                "Peran": "Pembanding" if daftar_pembanding(nama) else "Uji konsistensi",
                "n": int(x.size),
                "Rata-rata akurasi (%)": float(x.mean()),
                "IK 95% bawah (%)": lo,
                "IK 95% atas (%)": hi,
                "Rentang akurasi (poin)": float(x.max() - x.min()),
                "Simpangan baku tur": rk.simpangan_baku,
                "Koefisien variasi (%)": 100.0 * rk.simpangan_baku / rk.rata2,
                "Galat rata-rata (%)": float(100.0 - x.mean()),
            }
        )
    return pd.DataFrame(baris)


def uji_terhadap_target(
    kelompok: Mapping[str, Sequence[HasilEksekusi]],
) -> pd.DataFrame:
    """Uji Wilcoxon satu sampel: apakah akurasi MMAS lebih besar dari target.

    H0: median akurasi MMAS ≤ target (pembanding terbaik + 0,05 poin).
    H1: median akurasi MMAS > target. Taraf signifikansi α = 0,05.

    Uji SATU sampel dipakai karena sumber pembanding hanya melaporkan satu
    angka (tur terbaik), bukan hasil setiap percobaannya. Yang dapat diuji
    hanyalah 30 akurasi MMAS terhadap satu nilai acuan tetap (target).
    Bandingkan dengan uji_ablasi, yang memiliki dua kelompok data lengkap.
    """
    from scipy import stats

    baris = []
    for nama, hasil in kelompok.items():
        target = target_akurasi(nama)
        x = _akurasi(hasil)
        if target is None or x.size == 0:
            continue
        lo, hi = interval_kepercayaan(x)
        d = x - target
        if np.all(d == 0):
            p, w = 1.0, 0.0
        else:
            uji = stats.wilcoxon(d, alternative="greater")
            p, w = float(uji.pvalue), float(uji.statistic)
        baris.append(
            {
                "Instans": nama,
                "Jenis uji": "Wilcoxon satu sampel (30 nilai vs 1 target)",
                "n": int(x.size),
                "Median akurasi (%)": float(np.median(x)),
                "Rata-rata akurasi (%)": float(x.mean()),
                "IK 95% bawah (%)": lo,
                "IK 95% atas (%)": hi,
                "Target (%)": target,
                "Statistik W": w,
                "p-value (Wilcoxon)": format_p(p),
                "Kesimpulan": (
                    "Signifikan lebih tinggi dari target"
                    if p < 0.05
                    else "Belum signifikan"
                ),
            }
        )
    return pd.DataFrame(baris)


def uji_ablasi(
    dengan: Sequence[HasilEksekusi], tanpa: Sequence[HasilEksekusi]
) -> pd.DataFrame:
    """Uji Mann-Whitney U: apakah akurasi dengan 2-Opt lebih tinggi daripada tanpa 2-Opt.

    Ukuran efek A12 (Vargha-Delaney) menyatakan peluang satu run dengan 2-Opt
    lebih akurat daripada satu run tanpa 2-Opt (0,5 = sama; 1 = selalu lebih baik).

    Uji DUA sampel dipakai karena kedua kelompok (dengan dan tanpa 2-Opt)
    dijalankan sendiri, sehingga hasil setiap eksekusi tersedia di kedua sisi.
    Bandingkan dengan uji_terhadap_target, yang hanya memiliki satu angka acuan.
    """
    from scipy import stats

    a, b = _akurasi(dengan), _akurasi(tanpa)
    u = stats.mannwhitneyu(a, b, alternative="greater")
    a12 = float(u.statistic) / (len(a) * len(b))
    return pd.DataFrame(
        [
            {
                "Jenis uji": "Mann-Whitney U dua sampel (30 nilai vs 30 nilai)",
                "n per kelompok": f"{len(a)} dan {len(b)}",
                "Median dengan 2-Opt (%)": float(np.median(a)),
                "Median tanpa 2-Opt (%)": float(np.median(b)),
                "Rata-rata dengan 2-Opt (%)": float(a.mean()),
                "Rata-rata tanpa 2-Opt (%)": float(b.mean()),
                "Selisih rata-rata (poin)": float(a.mean() - b.mean()),
                "Statistik U": float(u.statistic),
                "p-value (Mann-Whitney)": format_p(float(u.pvalue)),
                "Ukuran efek A12": a12,
                "Kesimpulan": (
                    "2-Opt meningkatkan akurasi secara signifikan"
                    if u.pvalue < 0.05
                    else "Perbedaan belum signifikan"
                ),
            }
        ]
    )


# ===================================================== sensitivitas parameter
NILAI_SENSITIVITAS: Dict[str, List[float]] = {
    "rho": [0.5, 0.7, 0.8, 0.9, 0.98],
    "beta": [1.0, 2.0, 3.0, 5.0],
    "jumlah_semut": [10, 25, 50],
    "alpha": [0.5, 1.0, 2.0],
}

LABEL_PARAMETER = {
    "rho": "Persistensi ρ",
    "beta": "Bobot heuristik β",
    "jumlah_semut": "Jumlah semut m",
    "alpha": "Bobot feromon α",
}


def jalankan_sensitivitas(
    nama: str,
    dasar: ParameterMMAS,
    seeds: Sequence[int],
    proses: int = 1,
    ulang: bool = False,
    folder: Optional[Path] = None,
    nilai: Optional[Mapping[str, Sequence[float]]] = None,
) -> pd.DataFrame:
    """Mengubah satu parameter setiap kali, parameter lain tetap pada nilai dasar."""
    from mmas_pcb import sajian

    folder = Path(folder or sajian.FOLDER_HASIL / "sensitivitas" / nama)
    baris = []
    for param, daftar in (nilai or NILAI_SENSITIVITAS).items():
        for v in daftar:
            v_cast = int(v) if param == "jumlah_semut" else float(v)
            ubah: Dict[str, Any] = {param: v_cast}
            p = replace(dasar, **ubah)
            teks = angka(v_cast, 0 if param == "jumlah_semut" else 2)
            sub = folder / f"{param}_{teks.replace(',', '_')}"
            hasil = sajian.jalankan_atau_muat(
                nama, p, seeds, proses=proses, ulang=ulang, folder=sub
            )
            x = _akurasi(hasil)
            baris.append(
                {
                    "Parameter": LABEL_PARAMETER[param],
                    "kode": param,
                    "Nilai": v_cast,
                    "Bawaan": "Ya" if getattr(dasar, param) == v_cast else "",
                    "Akurasi rata-rata (%)": float(x.mean()),
                    "Simpangan baku": float(x.std(ddof=1)) if x.size > 1 else 0.0,
                    "Akurasi terbaik (%)": float(x.max()),
                    "Waktu rata-rata (detik)": float(
                        np.mean([r.waktu_detik for r in hasil])
                    ),
                }
            )
    return pd.DataFrame(baris)


def gambar_sensitivitas(df: pd.DataFrame, figsize=None) -> Figure:
    """Satu panel per parameter: rata-rata akurasi dengan rentang ± simpangan baku."""
    kode = list(dict.fromkeys(df["kode"]))
    fig = Figure(figsize=figsize or (3.4 * len(kode), 3.6))
    sumbu = fig.subplots(1, len(kode), squeeze=False, sharey=True)[0]
    for ax, k in zip(sumbu, kode):
        d = df[df["kode"] == k]
        x = np.arange(len(d))
        warna = [
            grafik.WARNA_MMAS if b == "Ya" else grafik.WARNA_AKSEN for b in d["Bawaan"]
        ]
        ax.errorbar(
            x,
            d["Akurasi rata-rata (%)"],
            yerr=d["Simpangan baku"],
            fmt="none",
            ecolor="#999999",
            capsize=4,
            lw=1,
        )
        ax.scatter(x, d["Akurasi rata-rata (%)"], color=warna, s=40, zorder=3)
        ax.plot(x, d["Akurasi rata-rata (%)"], color="#bbbbbb", lw=0.8, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [angka(v, 0 if float(v).is_integer() else 2) for v in d["Nilai"]]
        )
        ax.set_title(d["Parameter"].iloc[0])
        grafik._gaya(ax)
    sumbu[0].set_ylabel("Akurasi rata-rata (%)")
    sumbu[0].yaxis.set_major_formatter(
        grafik.FuncFormatter(lambda v, _: angka(v, 1) + "%")
    )
    fig.text(
        0.5,
        -0.02,
        "Titik merah = nilai bawaan; garis vertikal = ± simpangan baku",
        ha="center",
        fontsize=8,
        style="italic",
    )
    fig.tight_layout()
    return fig


# ================================================================= skalabilitas
def tabel_skalabilitas(
    kelompok: Mapping[str, Sequence[HasilEksekusi]], instans: Mapping[str, InstansTSP]
) -> pd.DataFrame:
    baris = []
    for nama, hasil in kelompok.items():
        w = np.array([r.waktu_detik for r in hasil])
        it = np.array([r.iterasi_ditemukan for r in hasil])
        baris.append(
            {
                "Instans": nama,
                "Jumlah lubang": instans[nama].dimensi,
                "Waktu rata-rata (detik)": float(w.mean()),
                "Simpangan baku waktu": float(w.std(ddof=1)) if w.size > 1 else 0.0,
                "Iterasi ditemukan rata-rata": float(it.mean()),
                "Waktu per iterasi (ms)": float(
                    np.mean(
                        [r.waktu_detik / max(r.iterasi_dijalankan, 1) for r in hasil]
                    )
                    * 1000
                ),
            }
        )
    return pd.DataFrame(baris)


def gambar_skalabilitas(df: pd.DataFrame, figsize=(9, 3.6)) -> Figure:
    fig = Figure(figsize=figsize)
    ax1, ax2 = fig.subplots(1, 2)
    n = df["Jumlah lubang"].to_numpy()
    ax1.errorbar(
        n,
        df["Waktu rata-rata (detik)"],
        yerr=df["Simpangan baku waktu"],
        fmt="o-",
        color=grafik.WARNA_MMAS,
        capsize=4,
    )
    for xi, yi, lbl in zip(n, df["Waktu rata-rata (detik)"], df["Instans"]):
        ax1.annotate(
            lbl, (xi, yi), textcoords="offset points", xytext=(6, 6), fontsize=8
        )
    ax1.set_xlabel("Jumlah lubang")
    ax1.set_ylabel("Waktu rata-rata per eksekusi (detik)")
    ax1.set_title("Waktu komputasi")
    grafik._gaya(ax1)
    ax2.plot(n, df["Waktu per iterasi (ms)"], "o-", color=grafik.WARNA_AKSEN)
    ax2.set_xlabel("Jumlah lubang")
    ax2.set_ylabel("Waktu per iterasi (ms)")
    ax2.set_title("Biaya satu iterasi")
    grafik._gaya(ax2)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(grafik._ribuan)
    fig.tight_layout()
    return fig


# ===================================================================== 2-Opt
def _bersilangan(p1, p2, p3, p4) -> bool:
    def orientasi(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orientasi(p3, p4, p1), orientasi(p3, p4, p2)
    d3, d4 = orientasi(p1, p2, p3), orientasi(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def jumlah_persilangan(instans: InstansTSP, tur: np.ndarray) -> int:
    """Banyaknya pasangan sisi tur yang saling bersilangan."""
    xy = instans.koordinat[np.asarray(tur)]
    n = len(xy)
    sisi = [(xy[i], xy[(i + 1) % n]) for i in range(n)]
    total = 0
    for i in range(n):
        a, b = sisi[i]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = sisi[j]
            if _bersilangan(a, b, c, d):
                total += 1
    return total


def efek_2opt(instans: InstansTSP, p: ParameterMMAS, seed: int = 1):
    """Tur satu semut sebelum dan sesudah 2-Opt (feromon awal seragam)."""
    m = MMAS(instans, p)
    inti.atur_seed(seed)
    tau = np.ones((instans.dimensi, instans.dimensi))
    info = inti.hitung_info_pilihan(tau, m.eta_beta, p.alpha)
    sebelum = inti.bangun_tur(info, m.kandidat, 0)
    sesudah = sebelum.copy()
    inti.dua_opt(sesudah, m.jarak, m.kandidat)
    return sebelum, sesudah


def gambar_efek_2opt(
    instans: InstansTSP, sebelum: np.ndarray, sesudah: np.ndarray, figsize=(11, 5.2)
) -> Figure:
    fig = Figure(figsize=figsize)
    sumbu = fig.subplots(1, 2)
    xy = instans.koordinat
    for ax, tur, judul in (
        (sumbu[0], sebelum, "Tur semut sebelum 2-Opt"),
        (sumbu[1], sesudah, "Sesudah 2-Opt"),
    ):
        u = np.append(tur, tur[0])
        ax.plot(xy[u, 0], xy[u, 1], color=grafik.WARNA_AKSEN, lw=0.8)
        ax.scatter(xy[:, 0], xy[:, 1], s=6, color="#222222", zorder=3)
        L = int(instans.jarak[tur, np.roll(tur, -1)].sum())
        ax.set_title(
            f"{judul}\npanjang {angka(L)}, {angka(jumlah_persilangan(instans, tur))} persilangan",
            fontsize=10,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


__all__ = [
    "SELISIH_MINIMAL",
    "info_lingkungan",
    "simpan_lingkungan",
    "verifikasi_program",
    "tabel_kekuatan",
    "tabel_konsistensi",
    "uji_terhadap_target",
    "uji_ablasi",
    "jalankan_sensitivitas",
    "gambar_sensitivitas",
    "tabel_skalabilitas",
    "gambar_skalabilitas",
    "efek_2opt",
    "gambar_efek_2opt",
    "jumlah_persilangan",
]
