"""MAX-MIN Ant System terintegrasi 2-Opt (Algoritma II-1).

Pengaturan bawaan mengikuti MMAS dengan pencarian lokal pada
Stützle and Hoos (2000): m = 25, alpha = 1, beta = 2, rho = 0,8,
daftar kandidat 20, tau_min = tau_max / (2n), serta jadwal pembaruan
yang berangsur bergeser dari iteration-best ke global-best.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

import numpy as np

from mmas_pcb import inti
from mmas_pcb.tsplib import InstansTSP, akurasi_persen, gap_persen


@dataclass
class ParameterMMAS:
    """Parameter MMAS terintegrasi 2-Opt (Tabel III-3)."""

    jumlah_semut: int = 25  # m
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.8  # persistensi feromon; laju penguapan = 1 - rho
    iterasi_maks: int = 1000
    ukuran_kandidat: int = 20
    pakai_2opt: bool = True
    # Batas waktu per eksekusi dalam detik (0 = tanpa batas)
    batas_waktu: float = 0.0
    # Berhenti lebih awal bila nilai optimum sudah tercapai
    berhenti_saat_optimum: bool = True

    def validasi(self) -> None:
        if self.jumlah_semut < 1:
            raise ValueError("Jumlah semut minimal 1.")
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("rho (persistensi) harus 0 <= rho < 1.")
        if self.iterasi_maks < 1:
            raise ValueError("Iterasi maksimum minimal 1.")
        if self.ukuran_kandidat < 1:
            raise ValueError("Ukuran daftar kandidat minimal 1.")


@dataclass
class HasilEksekusi:
    """Hasil satu kali eksekusi MMAS."""

    nama_instans: str
    seed: int
    panjang_terbaik: int
    tur_terbaik: np.ndarray
    iterasi_ditemukan: int
    iterasi_dijalankan: int
    waktu_detik: float
    riwayat_terbaik: List[int] = field(default_factory=list)
    riwayat_iterasi: List[int] = field(default_factory=list)
    riwayat_rata2: List[float] = field(default_factory=list)
    optimum: Optional[int] = None
    parameter: Optional[dict] = None

    @property
    def gap(self) -> Optional[float]:
        if self.optimum is None:
            return None
        return gap_persen(self.panjang_terbaik, self.optimum)

    @property
    def akurasi(self) -> Optional[float]:
        if self.optimum is None:
            return None
        return akurasi_persen(self.panjang_terbaik, self.optimum)


def frekuensi_global_best(t: int) -> int:
    """Jadwal pembaruan dari Stützle and Hoos (2000), bagian 5.

    Mengembalikan f_gb: setiap f_gb iterasi, global-best yang memperbarui
    feromon. Nilai 0 berarti hanya iteration-best yang dipakai.
    """
    if t <= 25:
        return 0
    if t <= 75:
        return 5
    if t <= 125:
        return 3
    if t <= 250:
        return 2
    return 1


class MMAS:
    """MAX-MIN Ant System terintegrasi 2-Opt untuk satu instans TSP."""

    def __init__(self, instans: InstansTSP, parameter: Optional[ParameterMMAS] = None):
        self.instans = instans
        self.p = parameter or ParameterMMAS()
        self.p.validasi()
        self.jarak = instans.jarak
        n = instans.dimensi
        with np.errstate(divide="ignore"):
            eta = 1.0 / self.jarak.astype(np.float64)  # Persamaan (II-4)
        eta[~np.isfinite(eta)] = 0.0
        np.fill_diagonal(eta, 0.0)
        # Titik berimpit (jarak 0) diberi visibilitas besar namun terbatas
        eta[(self.jarak == 0) & ~np.eye(n, dtype=bool)] = 1e6
        self.eta = eta
        self.eta_beta = eta**self.p.beta
        self.kandidat = inti.daftar_kandidat(self.jarak, self.p.ukuran_kandidat)

    def batas_feromon(self, panjang_gb: float) -> tuple:
        """tau_max (Persamaan II-9) dan tau_min = tau_max / (2n)."""
        n = self.instans.dimensi
        tau_max = 1.0 / ((1.0 - self.p.rho) * panjang_gb)
        tau_min = tau_max / (2.0 * n)
        return tau_min, tau_max

    def jalankan(
        self,
        seed: int,
        kabar: Optional[Callable[[int, int, int], None]] = None,
        hentikan: Optional[Callable[[], bool]] = None,
    ) -> HasilEksekusi:
        """Menjalankan satu eksekusi MMAS dengan seed tertentu.

        kabar(iterasi, panjang_terbaik, panjang_iterasi) dipanggil setiap iterasi.
        hentikan() dapat mengembalikan True untuk menghentikan eksekusi.
        """
        p = self.p
        n = self.instans.dimensi
        optimum = self.instans.optimum
        inti.atur_seed(seed)
        mulai = time.perf_counter()

        # Perkiraan awal tau_max dari tur nearest neighbour + 2-Opt
        tur_awal = inti.tur_nearest_neighbour(
            self.jarak, int(np.random.default_rng(seed).integers(n))
        )
        if p.pakai_2opt:
            inti.dua_opt(tur_awal, self.jarak, self.kandidat)
        panjang_gb = int(inti.panjang_tur(tur_awal, self.jarak))
        tur_gb = tur_awal.copy()
        iterasi_gb = 0
        tau_min, tau_max = self.batas_feromon(panjang_gb)
        tau = np.full((n, n), tau_max, dtype=np.float64)  # inisialisasi pada tau_max

        riwayat_terbaik: List[int] = []
        riwayat_iterasi: List[int] = []
        riwayat_rata2: List[float] = []
        t = 0
        for t in range(1, p.iterasi_maks + 1):
            info = inti.hitung_info_pilihan(tau, self.eta_beta, p.alpha)
            tur_ib, panjang_ib, rata2 = inti.satu_iterasi(
                info, self.kandidat, self.jarak, p.jumlah_semut, p.pakai_2opt
            )
            panjang_ib = int(panjang_ib)
            if panjang_ib < panjang_gb:
                panjang_gb = panjang_ib
                tur_gb = tur_ib.copy()
                iterasi_gb = t
                tau_min, tau_max = self.batas_feromon(panjang_gb)

            f_gb = frekuensi_global_best(t)
            if f_gb > 0 and t % f_gb == 0:
                inti.perbarui_feromon(tau, tur_gb, panjang_gb, p.rho, tau_min, tau_max)
            else:
                inti.perbarui_feromon(tau, tur_ib, panjang_ib, p.rho, tau_min, tau_max)

            riwayat_terbaik.append(panjang_gb)
            riwayat_iterasi.append(panjang_ib)
            riwayat_rata2.append(float(rata2))
            if kabar is not None:
                kabar(t, panjang_gb, panjang_ib)
            if (
                p.berhenti_saat_optimum
                and optimum is not None
                and panjang_gb <= optimum
            ):
                break
            if p.batas_waktu > 0 and time.perf_counter() - mulai >= p.batas_waktu:
                break
            if hentikan is not None and hentikan():
                break

        return HasilEksekusi(
            nama_instans=self.instans.nama,
            seed=seed,
            panjang_terbaik=panjang_gb,
            tur_terbaik=tur_gb,
            iterasi_ditemukan=iterasi_gb,
            iterasi_dijalankan=t,
            waktu_detik=time.perf_counter() - mulai,
            riwayat_terbaik=riwayat_terbaik,
            riwayat_iterasi=riwayat_iterasi,
            riwayat_rata2=riwayat_rata2,
            optimum=optimum,
            parameter=asdict(p),
        )
