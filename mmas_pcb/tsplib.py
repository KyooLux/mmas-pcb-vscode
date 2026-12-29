"""Pembaca berkas TSPLIB (.tsp) dan perhitungan jarak EUC_2D.

Mengikuti dokumen TSPLIB 95 (Reinelt, 1995):
    xd = x[i] - x[j]; yd = y[i] - y[j]
    dij = nint(sqrt(xd*xd + yd*yd))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# Nilai optimum dari TSPLIB (Reinelt, 1995)
NILAI_OPTIMUM: Dict[str, int] = {
    "pcb442": 50778,
    "pcb1173": 56892,
    "pcb3038": 137694,
    # Instans pengeboran tambahan untuk pengujian pada layout lain (revisi)
    "fl417": 11861,
    "d493": 35002,
    "u574": 36905,
    "u1060": 224094,
    "d1291": 50801,
    "fl1400": 20127,
    "u2152": 64253,
    "u2319": 234256,
    "fl3795": 28772,
}


@dataclass
class InstansTSP:
    """Satu instans TSP beserta koordinat dan matriks jaraknya."""

    nama: str
    komentar: str
    dimensi: int
    tipe_jarak: str
    koordinat: np.ndarray  # bentuk (n, 2)
    optimum: Optional[int] = None
    # Satuan koordinat dan konversinya. Untuk TSPLIB satuan aslinya tidak
    # disebutkan; 1 unit = 1 mil (0,0254 mm) hanya asumsi untuk simulasi.
    satuan: str = "unit TSPLIB"
    mm_per_unit: float = 0.0254
    # Koordinat dikalikan skala_jarak sebelum dibulatkan (nint). TSPLIB = 1.
    # Untuk papan dalam mm dipakai 1000 (ketelitian 1 mikrometer).
    skala_jarak: float = 1.0
    diameter: Optional[np.ndarray] = None  # diameter lubang (mm), opsional
    jarak: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.tipe_jarak != "EUC_2D":
            raise ValueError(
                f"Tipe jarak {self.tipe_jarak} belum didukung, hanya EUC_2D."
            )
        if self.koordinat.shape != (self.dimensi, 2):
            raise ValueError(
                f"Jumlah koordinat ({self.koordinat.shape[0]}) tidak sama "
                f"dengan DIMENSION ({self.dimensi})."
            )
        if self.dimensi < 4:
            raise ValueError("Minimal dibutuhkan 4 lubang.")
        self.jarak = matriks_jarak_euc2d(self.koordinat * self.skala_jarak)

    def panjang_dalam_satuan(self, panjang_jarak: float) -> float:
        """Mengubah panjang tur (satuan matriks jarak) ke satuan koordinat."""
        return panjang_jarak / self.skala_jarak

    def panjang_mm(self, panjang_jarak: float) -> float:
        return self.panjang_dalam_satuan(panjang_jarak) * self.mm_per_unit


def buat_instans(
    nama: str,
    koordinat: np.ndarray,
    satuan: str = "mm",
    komentar: str = "-",
    diameter: Optional[np.ndarray] = None,
) -> InstansTSP:
    """Membuat instans dari daftar koordinat lubang (misalnya hasil impor CSV/Excellon).

    Koordinat dalam mm dikalikan 1000 sebelum dibulatkan, sehingga jarak
    dihitung dengan ketelitian 1 mikrometer.
    """
    xy = np.asarray(koordinat, dtype=np.float64).reshape(-1, 2)
    return InstansTSP(
        nama=nama,
        komentar=komentar,
        dimensi=xy.shape[0],
        tipe_jarak="EUC_2D",
        koordinat=xy,
        optimum=NILAI_OPTIMUM.get(nama),
        satuan=satuan,
        mm_per_unit=1.0 if satuan == "mm" else 0.0254,
        skala_jarak=1000.0 if satuan == "mm" else 1.0,
        diameter=diameter,
    )


def nint(x: np.ndarray) -> np.ndarray:
    """Pembulatan ke bilangan bulat terdekat seperti fungsi nint TSPLIB.

    TSPLIB menulis nint(x) sebagai (int)(x + 0.5) untuk x >= 0.
    np.rint tidak dipakai karena membulatkan 0,5 ke bilangan genap.
    """
    return np.floor(x + 0.5).astype(np.int64)


def matriks_jarak_euc2d(koordinat: np.ndarray, blok: int = 256) -> np.ndarray:
    """Matriks jarak EUC_2D (bilangan bulat) untuk seluruh pasangan titik.

    Baris matriks dihitung per blok agar memori sementara tetap kecil pada instans besar
    (misalnya fl3795) ketika banyak proses berjalan bersamaan. Hasilnya sama persis dengan
    menghitung seluruh pasangan sekaligus.
    """
    xy = koordinat.astype(np.float64)
    n = len(xy)
    d = np.empty((n, n), dtype=np.int64)
    for awal in range(0, n, blok):
        akhir = min(awal + blok, n)
        selisih = xy[awal:akhir, None, :] - xy[None, :, :]
        d[awal:akhir] = nint(np.sqrt((selisih**2).sum(axis=2)))
    np.fill_diagonal(d, 0)
    return d


def baca_tsp(path: str | Path) -> InstansTSP:
    """Membaca berkas .tsp berformat TSPLIB."""
    path = Path(path)
    spesifikasi: Dict[str, str] = {}
    koordinat = []
    bagian_koordinat = False
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for baris in f:
            baris = baris.strip()
            if not baris:
                continue
            if baris.upper().startswith("EOF"):
                break
            if bagian_koordinat:
                bagian = baris.split()
                if len(bagian) < 3:
                    continue
                koordinat.append((float(bagian[1]), float(bagian[2])))
                continue
            if baris.upper().startswith("NODE_COORD_SECTION"):
                bagian_koordinat = True
                continue
            if ":" in baris:
                kunci, nilai = baris.split(":", 1)
                spesifikasi[kunci.strip().upper()] = nilai.strip()

    nama = spesifikasi.get("NAME", path.stem)
    if "DIMENSION" not in spesifikasi:
        raise ValueError("Berkas tidak memuat DIMENSION.")
    return InstansTSP(
        nama=nama,
        komentar=spesifikasi.get("COMMENT", "-"),
        dimensi=int(spesifikasi["DIMENSION"]),
        tipe_jarak=spesifikasi.get("EDGE_WEIGHT_TYPE", "EUC_2D").upper(),
        koordinat=np.array(koordinat, dtype=np.float64),
        optimum=NILAI_OPTIMUM.get(nama),
    )


def panjang_tur(tur: np.ndarray, jarak: np.ndarray) -> int:
    """Panjang tur tertutup (Persamaan II-1)."""
    tur = np.asarray(tur)
    return int(jarak[tur, np.roll(tur, -1)].sum())


def tur_valid(tur: np.ndarray, n: int) -> bool:
    """True jika tur mengunjungi setiap titik 0..n-1 tepat satu kali."""
    tur = np.asarray(tur)
    return tur.shape == (n,) and np.array_equal(np.sort(tur), np.arange(n))


def gap_persen(panjang: float, optimum: float) -> float:
    """Gap terhadap nilai optimum dalam persen (Persamaan II-13)."""
    return (panjang - optimum) / optimum * 100.0


def akurasi_persen(panjang: float, optimum: float) -> float:
    """Akurasi = 100% - gap (Persamaan II-14)."""
    return 100.0 - gap_persen(panjang, optimum)
