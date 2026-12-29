"""Grafik untuk perangkat lunak dan laporan skripsi.

Semua fungsi mengembalikan objek matplotlib Figure (tanpa pyplot) agar
dapat ditampilkan langsung di notebook maupun disimpan sebagai PNG.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from mmas_pcb.format_id import angka
from mmas_pcb.pembanding import daftar_pembanding, target_akurasi

# Palet retro: merah bata untuk MMAS, cokelat abu untuk pembanding, tinta untuk garis
WARNA_MMAS = "#b5463c"
WARNA_MMAS_2 = "#d4917f"
WARNA_PEMBANDING = "#a8998a"
WARNA_AKSEN = "#3a3431"
WARNA_GARIS = "#3a3431"

_ribuan = FuncFormatter(lambda x, _: angka(x, 0))
_persen = FuncFormatter(lambda x, _: angka(x, 0) + "%")


# Gaya cetak untuk skripsi: latar putih, huruf serif seperti isi naskah
GAYA_LAPORAN: Dict[str, Any] = {
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "axes.edgecolor": "#333333",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "grid.color": "#dddddd",
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#bbbbbb",
    "legend.fancybox": False,
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Liberation Serif",
        "DejaVu Serif",
    ],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
}

DPI_LAPORAN = 300


@contextmanager
def gaya_laporan() -> Iterator[None]:
    """Konteks gaya cetak. Pengaturan matplotlib dipulihkan setelah keluar."""
    with matplotlib.rc_context(GAYA_LAPORAN):  # type: ignore[arg-type]
        yield


def _fg() -> str:
    """Warna teks aktif (mengikuti tema terang/gelap dari rcParams)."""
    return str(matplotlib.rcParams["text.color"])


def _gaya(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linewidth=0.8)
    ax.set_axisbelow(True)


def gambar_titik(instans, figsize=(6, 5)) -> Figure:
    """Sebaran koordinat lubang bor."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    xy = instans.koordinat
    ax.scatter(xy[:, 0], xy[:, 1], s=6 if instans.dimensi > 1000 else 10, color=_fg())
    ax.set_title(f"Sebaran lubang bor {instans.nama} ({angka(instans.dimensi)} titik)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    _gaya(ax)
    fig.tight_layout()
    return fig


def gambar_rute(
    instans, tur: np.ndarray, panjang: Optional[int] = None, figsize=(6, 5)
) -> Figure:
    """Rute pengeboran (tur tertutup) di atas koordinat lubang."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    xy = instans.koordinat
    urut = np.append(tur, tur[0])
    ax.plot(
        xy[urut, 0],
        xy[urut, 1],
        color=WARNA_GARIS,
        linewidth=0.8 if instans.dimensi > 1000 else 1.0,
    )
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=4 if instans.dimensi > 1000 else 8,
        color=_fg(),
        zorder=3,
    )
    ax.scatter(
        [xy[tur[0], 0]],
        [xy[tur[0], 1]],
        s=50,
        color=WARNA_MMAS,
        zorder=4,
        label="Titik awal",
    )
    judul = f"Rute pengeboran {instans.nama}"
    if panjang is not None and not instans.optimum:
        # papan sendiri: tampilkan panjang dalam satuan koordinat (mis. mm)
        judul += (
            f"\nPanjang lintasan {angka(instans.panjang_dalam_satuan(panjang), 1)}"
            f" {instans.satuan}"
        )
    elif panjang is not None:
        judul += f"\nPanjang tur {angka(panjang)}"
        if instans.optimum:
            ak = 100.0 - (panjang - instans.optimum) / instans.optimum * 100.0
            judul += f", akurasi {angka(ak, 3)}%"
    ax.set_title(judul)
    ax.set_aspect("equal", adjustable="box")
    # legenda di bawah sumbu agar tidak menutupi lubang bor
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=8, frameon=False
    )
    _gaya(ax)
    fig.tight_layout()
    return fig


def gambar_konvergensi(hasil, figsize=(7, 4)) -> Figure:
    """Konvergensi satu eksekusi: terbaik sejauh ini dan terbaik per iterasi."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    t = np.arange(1, len(hasil.riwayat_terbaik) + 1)
    if len(hasil.riwayat_iterasi) == len(
        t
    ):  # tidak ada pada hasil yang dimuat dari CSV
        ax.plot(
            t,
            hasil.riwayat_iterasi,
            color=WARNA_PEMBANDING,
            linewidth=0.8,
            label="Terbaik iterasi",
        )
    ax.plot(
        t,
        hasil.riwayat_terbaik,
        color=WARNA_MMAS,
        linewidth=1.8,
        label="Terbaik sejauh ini",
    )
    if hasil.optimum:
        ax.axhline(
            hasil.optimum,
            color=WARNA_AKSEN,
            linestyle="--",
            linewidth=1,
            label=f"Optimum {angka(hasil.optimum)}",
        )
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Panjang tur")
    ax.yaxis.set_major_formatter(_ribuan)
    ax.set_title(
        f"Konvergensi {hasil.nama_instans} (seed {hasil.seed}{_akhiran([hasil])})"
    )
    ax.legend(fontsize=8)
    _gaya(ax)
    fig.tight_layout()
    return fig


def nama_varian(hasil: Sequence) -> str:
    """ "MMAS + 2-Opt" atau "MMAS tanpa 2-Opt" menurut parameter eksekusi."""
    p = (hasil[0].parameter or {}) if hasil else {}
    return "MMAS + 2-Opt" if p.get("pakai_2opt", True) else "MMAS tanpa 2-Opt"


def _akhiran(hasil: Sequence) -> str:
    return ", tanpa 2-Opt" if nama_varian(hasil) != "MMAS + 2-Opt" else ""


def gambar_konvergensi_eksperimen(hasil: Sequence, figsize=(7, 4)) -> Figure:
    """Rata-rata konvergensi seluruh eksekusi beserta rentang min-maks."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    T = max(len(r.riwayat_terbaik) for r in hasil)
    data = np.array(
        [
            np.pad(r.riwayat_terbaik, (0, T - len(r.riwayat_terbaik)), mode="edge")
            for r in hasil
        ],
        dtype=np.float64,
    )
    t = np.arange(1, T + 1)
    ax.fill_between(
        t,
        data.min(axis=0),
        data.max(axis=0),
        color=WARNA_MMAS,
        alpha=0.15,
        label="Rentang min-maks",
    )
    ax.plot(
        t,
        data.mean(axis=0),
        color=WARNA_MMAS,
        linewidth=1.8,
        label="Rata-rata terbaik sejauh ini",
    )
    opt = hasil[0].optimum
    if opt:
        ax.axhline(
            opt,
            color=WARNA_AKSEN,
            linestyle="--",
            linewidth=1,
            label=f"Optimum {angka(opt)}",
        )
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Panjang tur")
    ax.yaxis.set_major_formatter(_ribuan)
    ax.set_title(
        f"Konvergensi {hasil[0].nama_instans} ({len(hasil)} eksekusi{_akhiran(hasil)})"
    )
    ax.legend(fontsize=8)
    _gaya(ax)
    fig.tight_layout()
    return fig


def gambar_sebaran(
    hasil: Sequence, figsize=(7, 4), nilai=None, label_nilai: str = ""
) -> Figure:
    """Akurasi setiap eksekusi (titik) beserta boxplot."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    if nilai is not None:
        ak = np.asarray(nilai, dtype=float)
        label = label_nilai or "Panjang tur"
    else:
        ak = np.array([r.akurasi for r in hasil if r.akurasi is not None])
        if ak.size == 0:
            ak = np.array([r.panjang_terbaik for r in hasil], dtype=float)
            label = "Panjang tur"
        else:
            label = "Akurasi (%)"
    gaya_box: Dict[str, Any] = dict(
        widths=0.5,
        patch_artist=True,
        boxprops=dict(facecolor="#efe0c8", edgecolor=WARNA_GARIS),
        medianprops=dict(color=WARNA_MMAS),
    )
    try:  # matplotlib >= 3.10
        ax.boxplot(ak, orientation="horizontal", **gaya_box)
    except TypeError:  # matplotlib lama
        ax.boxplot(ak, vert=False, **gaya_box)
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, ak.size)
    ax.scatter(ak, 1 + jitter, s=18, color=WARNA_MMAS, zorder=3)
    ax.set_yticks([])
    ax.set_xlabel(label)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: angka(x, 2)))
    ax.set_title(
        f"Sebaran hasil {hasil[0].nama_instans} ({len(hasil)} eksekusi{_akhiran(hasil)})"
    )
    _gaya(ax)
    fig.tight_layout()
    return fig


def _isi_perbandingan(
    ax, ringkasan, ringkas: bool = False, label: str = "MMAS + 2-Opt"
) -> None:
    if ringkas:
        nama = ["MMAS\nterbaik", "MMAS\nrata-rata"]
    else:
        baris = label.replace("MMAS tanpa", "MMAS\ntanpa")
        nama = [f"{baris}\n(terbaik)", f"{baris}\n(rata-rata)"]
    nilai = [ringkasan.akurasi_terbaik or 0.0, ringkasan.akurasi_rata2 or 0.0]
    warna = [WARNA_MMAS, WARNA_MMAS_2]
    for p in daftar_pembanding(ringkasan.instans):
        nama.append(p.algoritma)
        nilai.append(p.akurasi)
        warna.append(WARNA_PEMBANDING)
    batang = ax.bar(nama, nilai, color=warna)
    for b, v in zip(batang, nilai):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.6,
            angka(v, 2) + "%",
            ha="center",
            fontsize=7 if ringkas else 8,
        )
    target = target_akurasi(ringkasan.instans)
    if target is not None:
        ax.axhline(
            target,
            color=WARNA_AKSEN,
            linestyle="--",
            linewidth=1,
            label=f"Target minimal {angka(target, 2)}%",
        )
        ax.legend(fontsize=7 if ringkas else 8, loc="lower right")
    ax.set_ylim(min(nilai) - 10 if min(nilai) > 10 else 0, 102)
    ax.yaxis.set_major_formatter(_persen)
    if ringkas:
        ax.tick_params(axis="x", labelsize=7)
    _gaya(ax)


def gambar_perbandingan(
    ringkasan, figsize=(7, 4), label: str = "MMAS + 2-Opt"
) -> Figure:
    """Diagram batang akurasi MMAS + 2-Opt terhadap pembanding dari literatur."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    _isi_perbandingan(ax, ringkasan, label=label)
    ax.set_ylabel("Akurasi")
    ax.set_title(f"Perbandingan akurasi pada {ringkasan.instans}")
    fig.tight_layout()
    return fig


def gambar_banding_rute(
    nama, panjang, satuan: str, figsize=(7, 4), judul: Optional[str] = None
) -> Figure:
    """Diagram batang panjang lintasan beberapa urutan pengeboran."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    warna = [WARNA_PEMBANDING] * (len(nama) - 1) + [WARNA_MMAS]
    batang = ax.bar(nama, panjang, color=warna)
    desimal = 0 if max(panjang) >= 1000 else 1
    for b, v in zip(batang, panjang):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            angka(v, desimal),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel(f"Panjang lintasan ({satuan})")
    ax.yaxis.set_major_formatter(_ribuan)
    ax.set_title(judul or "Panjang lintasan mata bor per urutan")
    _gaya(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------- rekap
def gambar_rekap_perbandingan(daftar_ringkasan: Sequence, figsize=None) -> Figure:
    """Satu panel perbandingan akurasi untuk setiap dataset, berdampingan."""
    n = len(daftar_ringkasan)
    fig = Figure(figsize=figsize or (3.6 * n + 0.6, 4))
    sumbu = fig.subplots(1, n, squeeze=False, sharey=True)[0]
    terendah = 100.0
    for ax, rk in zip(sumbu, daftar_ringkasan):
        _isi_perbandingan(ax, rk, ringkas=True)
        ax.set_title(f"{rk.instans} (n = {angka(rk.jumlah_eksekusi)} run)")
        terendah = min(terendah, ax.get_ylim()[0])
    sumbu[0].set_ylim(terendah, 102)
    sumbu[0].set_ylabel("Akurasi")
    fig.text(
        0.5,
        -0.01,
        "MMAS = MMAS + 2-Opt (penelitian ini); garis putus-putus = target minimal",
        ha="center",
        fontsize=8,
        style="italic",
    )
    fig.tight_layout()
    return fig


def _rata2_konvergensi(hasil: Sequence) -> np.ndarray:
    T = max(len(r.riwayat_terbaik) for r in hasil)
    data = np.array(
        [
            np.pad(r.riwayat_terbaik, (0, T - len(r.riwayat_terbaik)), mode="edge")
            for r in hasil
        ],
        dtype=np.float64,
    )
    return data.mean(axis=0)


_WARNA_SERI = [WARNA_MMAS, WARNA_AKSEN, "#d9a15b", "#5b7a8c", "#7a8c5b"]
_GARIS_SERI = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]


def gambar_rekap_konvergensi(kelompok: Dict[str, Sequence], figsize=(7, 4)) -> Figure:
    """Rata-rata galat (gap) terhadap iterasi untuk beberapa dataset sekaligus.

    Galat dipakai agar dataset dengan panjang tur berbeda dapat digambar
    pada sumbu yang sama. Sumbu iterasi memakai skala logaritmik.
    """
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    for k, (nama, hasil) in enumerate(kelompok.items()):
        opt = hasil[0].optimum
        if not opt:
            continue
        gap = (_rata2_konvergensi(hasil) - opt) / opt * 100.0
        t = np.arange(1, len(gap) + 1)
        ax.plot(
            t,
            gap,
            color=_WARNA_SERI[k % len(_WARNA_SERI)],
            linestyle=_GARIS_SERI[k % len(_GARIS_SERI)],
            linewidth=1.6,
            label=f"{nama} (akhir {angka(float(gap[-1]), 2)}%)",
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_ribuan)
    ax.set_xlabel("Iterasi (skala log)")
    ax.set_ylabel("Rata-rata galat terhadap optimum")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: angka(x, 1) + "%"))
    ax.set_ylim(bottom=0)
    ax.set_title("Konvergensi MMAS + 2-Opt pada seluruh dataset")
    ax.legend(fontsize=8)
    _gaya(ax)
    fig.tight_layout()
    return fig


def gambar_ablasi(
    instans: str, dengan: Sequence, tanpa: Sequence, figsize=(8, 3.8)
) -> Figure:
    """Pengaruh 2-Opt: sebaran akurasi dan rata-rata waktu, dengan dan tanpa 2-Opt."""
    fig = Figure(figsize=figsize)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 2]})
    label = ["MMAS + 2-Opt", "MMAS tanpa 2-Opt"]
    nilai: List[np.ndarray] = []
    for kel in (dengan, tanpa):
        ak = [r.akurasi for r in kel if r.akurasi is not None]
        nilai.append(np.array(ak if ak else [r.panjang_terbaik for r in kel], float))
    pakai_akurasi = dengan[0].optimum is not None
    gaya_box: Dict[str, Any] = dict(
        widths=0.5,
        patch_artist=True,
        medianprops=dict(color=WARNA_AKSEN),
    )
    try:
        bp = ax1.boxplot(nilai, tick_labels=label, **gaya_box)
    except TypeError:
        bp = ax1.boxplot(nilai, labels=label, **gaya_box)
    for kotak, w in zip(bp["boxes"], [WARNA_MMAS, WARNA_PEMBANDING]):
        kotak.set_facecolor(w)
        kotak.set_alpha(0.75)
    for i, v in enumerate(nilai, 1):
        ax1.text(
            i + 0.3,
            float(np.mean(v)),
            f"rata-rata\n{angka(float(np.mean(v)), 2)}{'%' if pakai_akurasi else ''}",
            va="center",
            fontsize=8,
        )
    ax1.set_xlim(0.5, 2.95)
    ax1.set_ylabel("Akurasi" if pakai_akurasi else "Panjang tur")
    if pakai_akurasi:
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: angka(x, 1) + "%"))
    ax1.set_title(f"Akurasi per run ({instans})")
    _gaya(ax1)

    waktu = [float(np.mean([r.waktu_detik for r in kel])) for kel in (dengan, tanpa)]
    batang = ax2.bar(label, waktu, color=[WARNA_MMAS, WARNA_PEMBANDING])
    for b, detik in zip(batang, waktu):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            detik,
            angka(detik, 1) + " s",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_ylabel("Rata-rata waktu per run (detik)")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: angka(x, 1)))
    ax2.set_title("Waktu komputasi")
    ax2.tick_params(axis="x", labelsize=8)
    _gaya(ax2)
    fig.tight_layout()
    return fig


def gambar_ablasi_konvergensi(
    instans: str, dengan: Sequence, tanpa: Sequence, figsize=(7, 4)
) -> Figure:
    """Rata-rata konvergensi MMAS dengan dan tanpa 2-Opt."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)
    for kel, nama, w, g in (
        (dengan, "MMAS + 2-Opt", WARNA_MMAS, "-"),
        (tanpa, "MMAS tanpa 2-Opt", WARNA_PEMBANDING, "--"),
    ):
        y = _rata2_konvergensi(kel)
        ax.plot(np.arange(1, len(y) + 1), y, color=w, linestyle=g, lw=1.8, label=nama)
    opt = dengan[0].optimum
    if opt:
        ax.axhline(
            opt,
            color=WARNA_AKSEN,
            linestyle=":",
            linewidth=1,
            label=f"Optimum {angka(opt)}",
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_ribuan)
    ax.set_xlabel("Iterasi (skala log)")
    ax.set_ylabel("Rata-rata panjang tur terbaik")
    ax.yaxis.set_major_formatter(_ribuan)
    ax.set_title(f"Pengaruh 2-Opt terhadap konvergensi ({instans})")
    ax.legend(fontsize=8)
    _gaya(ax)
    fig.tight_layout()
    return fig
