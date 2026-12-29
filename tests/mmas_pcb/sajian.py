"""Penyajian hasil di notebook (VS Code / Jupyter) tanpa antarmuka grafis.

Modul ini membungkus inti algoritma menjadi fungsi yang mengembalikan
tabel (pandas) dan grafik (matplotlib) sehingga hasil tampil langsung di
bawah sel kode. Hasil eksperimen disimpan ke folder ``hasil/`` dan dimuat
ulang otomatis bila parameter dan seed-nya sama, sehingga notebook dapat
dibuka kembali tanpa mengulang eksekusi yang panjang.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from mmas_pcb import grafik, inti
from mmas_pcb.eksperimen import (
    bandingkan,
    hitung_ringkasan,
    jalankan_eksperimen,
    lulus_kriteria,
    simpan_hasil,
)
from mmas_pcb.format_id import angka
from mmas_pcb.mmas import HasilEksekusi, ParameterMMAS
from mmas_pcb.pembanding import SELISIH_MINIMAL, target_akurasi
from mmas_pcb.rekap import muat_folder
from mmas_pcb.impor import impor_berkas
from mmas_pcb.tsplib import InstansTSP

AKAR = Path(__file__).resolve().parent.parent
FOLDER_DATA = AKAR / "data"
FOLDER_HASIL = AKAR / "hasil"


# ------------------------------------------------------------ format tabel
def gaya(df: pd.DataFrame, desimal: Optional[Mapping[str, int]] = None):
    """Tabel dengan format angka Indonesia (titik ribuan, koma desimal)."""
    desimal = dict(desimal or {})
    fmt = {}
    for kolom in df.columns:
        if pd.api.types.is_bool_dtype(df[kolom]):
            continue
        if pd.api.types.is_numeric_dtype(df[kolom]):
            d = desimal.get(kolom, 0 if pd.api.types.is_integer_dtype(df[kolom]) else 2)
            fmt[kolom] = lambda x, d=d: "-" if pd.isna(x) else angka(float(x), d)
    return df.style.format(fmt).hide(axis="index")


# ------------------------------------------------------------- dataset
def path_dataset(nama: str) -> Path:
    """Berkas dataset di folder data: TSPLIB (.tsp) atau koordinat lubang (.csv)."""
    for ext in (".tsp", ".csv"):
        path = FOLDER_DATA / f"{nama}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Dataset {nama} tidak ditemukan di {FOLDER_DATA}")


def muat_dataset(nama: str) -> InstansTSP:
    return impor_berkas(path_dataset(nama))


def tabel_dataset(daftar: Sequence[InstansTSP]) -> pd.DataFrame:
    baris = []
    for ins in daftar:
        xy = ins.koordinat
        lebar, tinggi = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
        baris.append(
            {
                "Instans": ins.nama,
                "Jumlah lubang": ins.dimensi,
                "Nilai optimum": ins.optimum,
                "Lebar papan (unit)": int(round(float(lebar))),
                "Tinggi papan (unit)": int(round(float(tinggi))),
                "Keterangan": ins.komentar,
            }
        )
    return pd.DataFrame(baris)


def _nilai(x: float) -> str:
    return angka(x, 0) if float(x).is_integer() else angka(x, 2).rstrip("0")


def tabel_parameter(p: ParameterMMAS) -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                "Jumlah semut",
                "m",
                _nilai(p.jumlah_semut),
                "Setiap semut menerapkan 2-Opt",
            ],
            ["Bobot feromon", "α", _nilai(p.alpha), "Pengaruh feromon pada pemilihan"],
            ["Bobot heuristik", "β", _nilai(p.beta), "Pengaruh jarak (visibilitas)"],
            [
                "Persistensi feromon",
                "ρ",
                _nilai(p.rho),
                f"Laju penguapan 1 − ρ = {angka(1 - p.rho, 1)}",
            ],
            [
                "Iterasi maksimum",
                "-",
                _nilai(p.iterasi_maks),
                "Batas iterasi per eksekusi",
            ],
            [
                "Daftar kandidat",
                "-",
                _nilai(p.ukuran_kandidat),
                "Tetangga terdekat yang diperiksa",
            ],
            ["Pencarian lokal 2-Opt", "-", "Ya" if p.pakai_2opt else "Tidak", ""],
            [
                "Berhenti saat optimum",
                "-",
                "Ya" if p.berhenti_saat_optimum else "Tidak",
                "Eksekusi selesai bila optimum tercapai",
            ],
        ],
        columns=["Parameter", "Simbol", "Nilai", "Keterangan"],
    )


# --------------------------------------------------- jalankan atau muat
def _cocok(folder: Path, p: ParameterMMAS, seeds: Sequence[int]) -> bool:
    f = folder / "parameter.json"
    if not f.exists() or not (folder / "hasil_per_run.csv").exists():
        return False
    try:
        info = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return info.get("parameter") == asdict(p) and list(info.get("seeds", [])) == list(
        seeds
    )


def _muat_tur_terbaik(folder: Path, hasil: List[HasilEksekusi]) -> None:
    f = folder / "tur_terbaik.csv"
    if not f.exists() or not hasil:
        return
    with f.open(encoding="utf-8") as h:
        tur = [int(b["nomor_titik_tsplib"]) - 1 for b in csv.DictReader(h)]
    terbaik = min(hasil, key=lambda r: r.panjang_terbaik)
    terbaik.tur_terbaik = np.array(tur, dtype=np.int64)


def jalankan_atau_muat(
    nama: str,
    p: ParameterMMAS,
    seeds: Sequence[int],
    proses: int = 1,
    ulang: bool = False,
    folder: Optional[Path] = None,
) -> List[HasilEksekusi]:
    """Menjalankan eksperimen, atau memuat hasil tersimpan bila sudah ada.

    Hasil dianggap sama bila parameter dan daftar seed identik dengan yang
    tersimpan di ``parameter.json``. Gunakan ``ulang=True`` untuk memaksa
    eksekusi ulang. Hasil baru otomatis disimpan beserta grafik PNG.
    """
    akhiran = "" if p.pakai_2opt else "_tanpa2opt"
    folder = Path(folder or FOLDER_HASIL / f"{nama}{akhiran}")
    if not ulang and _cocok(folder, p, seeds):
        hasil = muat_folder(folder).hasil
        _muat_tur_terbaik(folder, hasil)
        print(f"{nama}: {len(hasil)} hasil dimuat dari {folder}")
        return hasil

    instans = muat_dataset(nama)
    print(
        f"{nama}: menjalankan {len(seeds)} eksekusi "
        f"({'dengan' if p.pakai_2opt else 'tanpa'} 2-Opt, {proses} proses paralel)"
    )

    def kabar(r: HasilEksekusi, selesai: int, total: int) -> None:
        ak = "-" if r.akurasi is None else angka(r.akurasi, 3) + "%"
        print(
            f"  [{selesai:>2}/{total}] seed {r.seed:>3}  panjang {angka(r.panjang_terbaik):>9}"
            f"  akurasi {ak:>8}  {angka(r.waktu_detik, 1):>6} s",
            flush=True,
        )

    hasil = jalankan_eksperimen(
        path_dataset(nama), p, seeds, proses=proses, kabar=kabar
    )
    simpan_hasil(hasil, folder, instans)
    print(f"  disimpan di {folder}")
    return hasil


# ------------------------------------------------------------- tabel hasil
def tabel_per_run(hasil: Sequence[HasilEksekusi]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Run": i,
                "Seed": r.seed,
                "Panjang tur": r.panjang_terbaik,
                "Gap (%)": r.gap,
                "Akurasi (%)": r.akurasi,
                "Iterasi ditemukan": r.iterasi_ditemukan,
                "Waktu (detik)": r.waktu_detik,
            }
            for i, r in enumerate(hasil, 1)
        ]
    )


def tabel_ringkasan(kelompok: Mapping[str, Sequence[HasilEksekusi]]) -> pd.DataFrame:
    """Statistik deskriptif panjang tur dan akurasi dari sekumpulan eksekusi.

    Masalah TSP adalah minimisasi, sehingga panjang tur minimum adalah tur
    terbaik (akurasi tertinggi) dan panjang tur maksimum adalah tur terburuk.
    """
    baris = []
    for nama, hasil in kelompok.items():
        rk = hitung_ringkasan(hasil)
        baris.append(
            {
                "Instans": nama,
                "Run": rk.jumlah_eksekusi,
                "Optimum": rk.optimum,
                "Terbaik (min)": rk.terbaik,
                "Median": rk.median,
                "Rata-rata": rk.rata2,
                "Terburuk (maks)": rk.terburuk,
                "Simpangan baku": rk.simpangan_baku,
                "Akurasi terbaik (%)": rk.akurasi_terbaik,
                "Akurasi median (%)": rk.akurasi_median,
                "Akurasi rata-rata (%)": rk.akurasi_rata2,
                "Akurasi terburuk (%)": rk.akurasi_terburuk,
                "Simpangan baku akurasi (poin)": rk.simpangan_baku_akurasi,
                "Mencapai optimum": rk.jumlah_mencapai_optimum,
                "Waktu rata-rata (detik)": rk.waktu_rata2,
            }
        )
    return pd.DataFrame(baris)


def tabel_perbandingan(hasil: Sequence[HasilEksekusi]) -> pd.DataFrame:
    """Akurasi MMAS + 2-Opt terhadap pembanding dari literatur (Tabel III-2)."""
    rk = hitung_ringkasan(hasil)
    baris = [
        {
            "Algoritma": grafik.nama_varian(hasil) + " (penelitian ini)",
            "Hasil": f"Panjang tur {angka(rk.terbaik)}",
            "Akurasi (%)": rk.akurasi_terbaik,
            "Selisih MMAS (poin)": np.nan,
            "MMAS unggul": "-",
            "Sumber": "-",
        }
    ]
    for b in bandingkan(rk):
        baris.append(
            {
                "Algoritma": b.algoritma,
                "Hasil": b.hasil_dilaporkan,
                "Akurasi (%)": b.akurasi,
                "Selisih MMAS (poin)": b.selisih_mmas,
                "MMAS unggul": "Ya" if b.mmas_unggul else "Tidak",
                "Sumber": b.sumber,
            }
        )
    return pd.DataFrame(baris)


def status_kriteria(hasil: Sequence[HasilEksekusi]) -> str:
    rk = hitung_ringkasan(hasil)
    target = target_akurasi(rk.instans)
    if target is None or rk.akurasi_terbaik is None:
        return (
            f"{rk.instans}: uji konsistensi (tanpa pembanding), "
            f"akurasi rata-rata {angka(rk.akurasi_rata2 or 0.0, 3)}%."
        )
    lulus = lulus_kriteria(rk)
    return (
        f"{rk.instans}: akurasi terbaik {angka(rk.akurasi_terbaik, 3)}%, "
        f"target {angka(target, 2)}% (pembanding terbaik + {angka(SELISIH_MINIMAL, 2)} poin) "
        f"→ {'LULUS' if lulus else 'BELUM LULUS'}"
    )


def tur_terbaik(hasil: Sequence[HasilEksekusi]) -> HasilEksekusi:
    return min(hasil, key=lambda r: r.panjang_terbaik)


# --------------------------------------------------------- simulasi mesin
def panjang_tur(instans: InstansTSP, tur: np.ndarray) -> int:
    t = np.asarray(tur)
    return int(instans.jarak[t, np.roll(t, -1)].sum())


def daftar_rute(
    instans: InstansTSP, tur_mmas: Optional[np.ndarray]
) -> Dict[str, np.ndarray]:
    """Urutan asli berkas, nearest neighbour, dan MMAS + 2-Opt."""
    rute = {
        "Urutan asli": np.arange(instans.dimensi),
        "Nearest neighbour": inti.tur_nearest_neighbour(instans.jarak, 0),
    }
    if tur_mmas is not None and len(tur_mmas) == instans.dimensi:
        rute["MMAS + 2-Opt"] = np.asarray(tur_mmas)
    return rute


def _waktu_kumulatif(
    instans: InstansTSP, tur: np.ndarray, v: float, t_bor: float
) -> np.ndarray:
    """Waktu selesai mengebor setiap lubang (detik), mesin mulai di lubang pertama."""
    xy = instans.koordinat[tur] * instans.mm_per_unit
    seg = np.hypot(*np.diff(xy, axis=0).T)
    t = np.empty(len(tur))
    t[0] = t_bor
    t[1:] = t_bor + np.cumsum(seg / v + t_bor)
    return t


def _fmt_waktu(detik: float) -> str:
    m, s = divmod(int(round(detik)), 60)
    j, m = divmod(m, 60)
    return f"{j}:{m:02d}:{s:02d}" if j else f"{m:02d}:{s:02d}"


def tabel_simulasi(
    instans: InstansTSP,
    rute: Mapping[str, np.ndarray],
    kecepatan_mm_s: float = 50.0,
    waktu_bor_s: float = 0.8,
) -> pd.DataFrame:
    """Panjang lintasan dan estimasi waktu mesin untuk setiap urutan."""
    baris = []
    acuan = None
    for nama, tur in rute.items():
        L = panjang_tur(instans, tur)
        mm = instans.panjang_mm(L)
        gerak = mm / kecepatan_mm_s
        bor = len(tur) * waktu_bor_s
        if acuan is None:
            acuan = mm
        baris.append(
            {
                "Urutan": nama,
                f"Panjang ({instans.satuan})": instans.panjang_dalam_satuan(L),
                "Panjang (mm)": mm,
                "Waktu gerak": _fmt_waktu(gerak),
                "Waktu bor": _fmt_waktu(bor),
                "Total waktu": _fmt_waktu(gerak + bor),
                "Porsi gerak (%)": gerak / (gerak + bor) * 100,
                "Hemat jarak vs urutan asli (%)": (1 - mm / acuan) * 100,
            }
        )
    return pd.DataFrame(baris)


def animasi_pengeboran(
    instans: InstansTSP,
    rute: Mapping[str, np.ndarray],
    kecepatan_mm_s: float = 50.0,
    waktu_bor_s: float = 0.8,
    jumlah_frame: int = 60,
    interval_ms: int = 120,
    dpi: int = 80,
):
    """Animasi mata bor untuk beberapa urutan sekaligus, pada skala waktu yang sama.

    Semua panel memakai jam mesin yang sama, sehingga urutan dengan lintasan
    lebih pendek selesai lebih dulu. Hasilnya objek HTML yang tampil di
    notebook dengan tombol putar, jeda, dan penggeser frame.
    """
    import matplotlib
    from matplotlib.animation import FuncAnimation
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from IPython.display import HTML

    matplotlib.rcParams["animation.embed_limit"] = 60
    nama = list(rute)
    waktu = {
        k: _waktu_kumulatif(instans, rute[k], kecepatan_mm_s, waktu_bor_s) for k in nama
    }
    t_maks = max(w[-1] for w in waktu.values())
    jam = np.linspace(0, t_maks, jumlah_frame)
    xy = instans.koordinat

    with grafik.gaya_laporan():
        fig = Figure(figsize=(4.8 * len(nama), 5.4), dpi=dpi)
        FigureCanvasAgg(fig)
        sumbu = fig.subplots(1, len(nama), squeeze=False)[0]
        objek = []
        for ax, k in zip(sumbu, nama):
            ax.scatter(xy[:, 0], xy[:, 1], s=4, color="#bbbbbb", zorder=1)
            (garis,) = ax.plot([], [], color=grafik.WARNA_AKSEN, lw=0.7, zorder=2)
            selesai = ax.scatter([], [], s=6, color=grafik.WARNA_MMAS, zorder=3)
            (kepala,) = ax.plot(
                [], [], marker="o", ms=7, mfc="none", mec=grafik.WARNA_MMAS, mew=2
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            # judul dua baris disiapkan dulu agar ruangnya ikut dihitung tata letak
            ax.set_title(f"{k}\n0/{len(rute[k])} lubang", fontsize=11)
            objek.append((ax, k, garis, selesai, kepala))
        fig.tight_layout()
        fig.subplots_adjust(top=0.86)

    def gambar(f: int):
        t = jam[f]
        keluar = []
        for ax, k, garis, selesai, kepala in objek:
            tur = rute[k]
            n = int(np.searchsorted(waktu[k], t, side="right"))
            n = max(1, min(n, len(tur)))
            p = xy[tur[:n]]
            garis.set_data(p[:, 0], p[:, 1])
            selesai.set_offsets(p)
            kepala.set_data([p[-1, 0]], [p[-1, 1]])
            jarak = instans.panjang_mm(
                int(instans.jarak[tur[: n - 1], tur[1:n]].sum()) if n > 1 else 0
            )
            status = "selesai" if n == len(tur) else _fmt_waktu(t)
            ax.set_title(
                f"{k}\n{n}/{len(tur)} lubang · {angka(jarak, 0)} mm · {status}",
                fontsize=11,
            )
            keluar += [garis, selesai, kepala]
        return keluar

    anim = FuncAnimation(fig, gambar, frames=jumlah_frame, interval=interval_ms)
    html = anim.to_jshtml(default_mode="once")
    return HTML(html)
