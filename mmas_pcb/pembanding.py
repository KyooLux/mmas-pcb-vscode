"""Nilai pembanding dari literatur (Tabel III-2).

Perbandingan hanya dilakukan pada pcb442 karena Halim and Ismail (2019) adalah
satu-satunya sumber yang mencantumkan parameter algoritma dan jumlah percobaan.
pcb1173 dan pcb3038 dipakai sebagai uji konsistensi (lihat INSTANS_KONSISTENSI
dan analisis.tabel_konsistensi), sehingga tidak memiliki pembanding.

Akurasi dihitung dari panjang tur yang dilaporkan terhadap nilai optimum
(50.778 untuk pcb442) dengan Persamaan (II-13) dan (II-14). Nilai pcb442 adalah tur terbaik dari lima percobaan pada Halim and
Ismail (2019), Tabel 3. Rata-rata galatnya (GA 9,73%, SA 13,08%, ACO 24,93%)
tidak dipakai sebagai pembanding karena kriteria penelitian membandingkan
hasil terbaik dengan hasil terbaik.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from mmas_pcb.format_id import angka
from mmas_pcb.tsplib import NILAI_OPTIMUM, akurasi_persen

# Selisih minimal agar algoritma usulan dinyatakan unggul (poin persentase)
SELISIH_MINIMAL = 0.05

# Instans tanpa pembanding, dipakai untuk menguji konsistensi hasil
INSTANS_KONSISTENSI = ("pcb1173", "pcb3038")


@dataclass(frozen=True)
class Pembanding:
    instans: str
    algoritma: str
    akurasi: float
    hasil_dilaporkan: str
    sumber: str


def _desimal(x: float) -> int:
    """Jumlah angka di belakang koma seperti yang tertulis pada sumber (0 s.d. 2)."""
    for d in (0, 1):
        if round(float(x), d) == float(x):
            return d
    return 2


def _dari_panjang(
    instans: str, algoritma: str, panjang: float, sumber: str
) -> Pembanding:
    return Pembanding(
        instans=instans,
        algoritma=algoritma,
        akurasi=akurasi_persen(panjang, NILAI_OPTIMUM[instans]),
        hasil_dilaporkan="Panjang tur " + angka(panjang, _desimal(panjang)),
        sumber=sumber,
    )


def _dari_galat(instans: str, algoritma: str, galat: float, sumber: str) -> Pembanding:
    return Pembanding(
        instans=instans,
        algoritma=algoritma,
        akurasi=100.0 - galat,
        hasil_dilaporkan="Galat " + angka(galat, 2) + "%",
        sumber=sumber,
    )


_HALIM = "Halim and Ismail (2019)"

PEMBANDING: Dict[str, List[Pembanding]] = {
    "pcb442": [
        _dari_panjang("pcb442", "GA", 54424.78, _HALIM),
        _dari_panjang("pcb442", "SA", 56207.01, _HALIM),
        _dari_panjang("pcb442", "ACO", 62543, _HALIM),
    ],
}


def daftar_pembanding(instans: str) -> List[Pembanding]:
    return PEMBANDING.get(instans, [])


def target_akurasi(instans: str) -> Optional[float]:
    """Akurasi pembanding terbaik ditambah selisih minimal 0,05."""
    daftar = daftar_pembanding(instans)
    if not daftar:
        return None
    return max(p.akurasi for p in daftar) + SELISIH_MINIMAL
