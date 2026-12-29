"""Impor koordinat lubang bor dari berbagai sumber.

* TSPLIB (.tsp)            : instans uji penelitian (pcb442, pcb1173, pcb3038)
* CSV (.csv / .txt)         : kolom x, y (mm), opsional diameter
* Excellon (.drl/.xln/.exc) : berkas bor hasil ekspor perangkat lunak desain PCB
                              seperti KiCad, EasyEDA, atau Altium
* Papan contoh              : papan sintetis untuk demonstrasi
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from mmas_pcb.tsplib import InstansTSP, baca_tsp, buat_instans


def impor_berkas(path: str | Path) -> InstansTSP:
    """Memilih pembaca berdasarkan ekstensi berkas."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".tsp":
        return baca_tsp(path)
    if ext in (".drl", ".xln", ".exc", ".drd", ".ncd", ".nc"):
        return baca_excellon(path)
    if ext in (".csv", ".txt"):
        teks = path.read_text(encoding="utf-8", errors="replace")
        if _mirip_excellon(teks):
            return baca_excellon(path)
        return baca_csv(path)
    raise ValueError(f"Format berkas {ext} belum didukung.")


# ---------------------------------------------------------------- CSV
def baca_csv(path: str | Path, nama: Optional[str] = None) -> InstansTSP:
    """CSV dengan kolom x dan y dalam mm. Pemisah koma, titik koma, atau tab.

    Baris judul bersifat opsional. Kolom diameter (d, dia, diameter) dibaca
    bila ada. Koma desimal didukung bila pemisah kolom adalah titik koma.
    """
    path = Path(path)
    teks = path.read_text(encoding="utf-8-sig", errors="replace")
    xy, dia = parse_csv(teks)
    return buat_instans(nama or path.stem, xy, "mm", f"Impor CSV {path.name}", dia)


def parse_csv(teks: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    contoh = teks[:2000]
    try:
        dialek = csv.Sniffer().sniff(contoh, delimiters=",;\t ")
        pemisah = dialek.delimiter
    except csv.Error:
        pemisah = ";" if ";" in contoh else ","
    baris = [
        b
        for b in csv.reader(io.StringIO(teks), delimiter=pemisah)
        if any(c.strip() for c in b)
    ]
    if not baris:
        raise ValueError("Berkas CSV kosong.")

    def angka(c: str) -> Optional[float]:
        c = c.strip()
        if pemisah != ",":
            c = c.replace(",", ".")
        try:
            return float(c)
        except ValueError:
            return None

    kepala = [c.strip().lower() for c in baris[0]]
    ix, iy, idia = 0, 1, None
    if any(angka(c) is None for c in baris[0][:2]):
        for i, k in enumerate(kepala):
            if k in ("x", "x_mm", "x (mm)", "pos x", "posx"):
                ix = i
            elif k in ("y", "y_mm", "y (mm)", "pos y", "posy"):
                iy = i
            elif k in ("d", "dia", "diameter", "diameter_mm", "drill"):
                idia = i
        baris = baris[1:]
    xy: List[Tuple[float, float]] = []
    dia: List[float] = []
    for b in baris:
        if len(b) <= max(ix, iy):
            continue
        x, y = angka(b[ix]), angka(b[iy])
        if x is None or y is None:
            continue
        xy.append((x, y))
        if idia is not None and len(b) > idia:
            dia.append(angka(b[idia]) or 0.0)
    if len(xy) < 4:
        raise ValueError("CSV harus memuat minimal 4 koordinat lubang.")
    return np.array(xy), (np.array(dia) if len(dia) == len(xy) else None)


# ----------------------------------------------------------- Excellon
def _mirip_excellon(teks: str) -> bool:
    return bool(re.search(r"^\s*M48", teks, re.M)) or bool(
        re.search(r"^\s*T\d+C[\d.]+", teks, re.M)
    )


def baca_excellon(path: str | Path, nama: Optional[str] = None) -> InstansTSP:
    path = Path(path)
    teks = path.read_text(encoding="utf-8", errors="replace")
    xy, dia = parse_excellon(teks)
    return buat_instans(nama or path.stem, xy, "mm", f"Impor Excellon {path.name}", dia)


def parse_excellon(teks: str) -> Tuple[np.ndarray, np.ndarray]:
    """Membaca koordinat lubang dari berkas Excellon.

    Mendukung satuan METRIC/INCH, angka desimal, dan angka bulat dengan
    nol depan (LZ) atau nol belakang (TZ). Format bulat bawaan 3.3 untuk
    METRIC dan 2.4 untuk INCH. Hasil selalu dalam mm.
    """
    inci = False
    nol = "TZ"
    fmt_metrik = (3, 3)
    fmt_inci = (2, 4)
    alat: dict = {}
    alat_aktif = None
    x = y = None
    titik: List[Tuple[float, float]] = []
    diameter: List[float] = []

    # Bila ada koordinat bertitik desimal, seluruh berkas dianggap format desimal
    mode_desimal = bool(re.search(r"[XY][+-]?\d*\.\d", teks.upper()))

    def nilai(s: str) -> float:
        if "." in s or mode_desimal:
            return float(s)
        tanda = -1.0 if s.startswith("-") else 1.0
        s = s.lstrip("+-")
        bulat, des = fmt_inci if inci else fmt_metrik
        if nol == "LZ":  # nol depan ditulis, nol belakang dihilangkan
            s = s.ljust(bulat + des, "0")
        return tanda * int(s) / (10**des)

    for mentah in teks.splitlines():
        b = mentah.strip().upper()
        if not b or b.startswith(";"):
            continue
        if b.startswith("INCH") or b.startswith("M72"):
            inci = True
        if b.startswith("METRIC") or b.startswith("M71"):
            inci = False
        if "LZ" in b and ("INCH" in b or "METRIC" in b):
            nol = "LZ"
        if "TZ" in b and ("INCH" in b or "METRIC" in b):
            nol = "TZ"
        m = re.search(r"FILE_FORMAT\s*=\s*(\d+):(\d+)", b)
        if m:
            f = (int(m.group(1)), int(m.group(2)))
            fmt_metrik = fmt_inci = f
        m = re.match(r"T(\d+)(?:F\d+)?(?:S\d+)?C([\d.]+)", b)
        if m:
            d = float(m.group(2))
            alat[int(m.group(1))] = d * 25.4 if inci else d
            continue
        m = re.match(r"T(\d+)$", b)
        if m:
            alat_aktif = int(m.group(1))
            continue
        if b.startswith("M30"):
            break
        if "G85" in b:  # slot: ambil titik awal saja
            b = b.split("G85")[0]
        mx = re.search(r"X([+-]?[\d.]+)", b)
        my = re.search(r"Y([+-]?[\d.]+)", b)
        if not mx and not my:
            continue
        if b.startswith(("G00", "G01", "G0X", "G1X")) and "G05" not in b:
            # gerakan routing, bukan lubang bor
            continue
        if mx:
            x = nilai(mx.group(1))
        if my:
            y = nilai(my.group(1))
        if x is None or y is None:
            continue
        faktor = 25.4 if inci else 1.0
        titik.append((x * faktor, y * faktor))
        diameter.append(alat.get(alat_aktif, 0.0) if alat_aktif is not None else 0.0)
    if len(titik) < 4:
        raise ValueError("Berkas Excellon harus memuat minimal 4 lubang.")
    return np.array(titik), np.array(diameter)


# ------------------------------------------------------- papan contoh
def papan_contoh(
    jumlah_ic: int = 6,
    jumlah_via: int = 40,
    lebar: float = 100.0,
    tinggi: float = 80.0,
    seed: int = 0,
) -> InstansTSP:
    """Papan sintetis: deretan pin IC DIP, pasangan kaki resistor, dan via acak."""
    rng = np.random.default_rng(seed)
    titik: List[Tuple[float, float]] = []
    dia: List[float] = []
    pitch = 2.54
    for _ in range(jumlah_ic):
        pin = int(rng.choice([8, 14, 16, 20]))
        x0 = rng.uniform(8, lebar - 15)
        y0 = rng.uniform(8, tinggi - pin / 2 * pitch - 8)
        for k in range(pin // 2):
            titik.append((x0, y0 + k * pitch))
            titik.append((x0 + 7.62, y0 + k * pitch))
            dia += [0.8, 0.8]
    for _ in range(jumlah_ic * 2):
        x0, y0 = rng.uniform(5, lebar - 15), rng.uniform(5, tinggi - 5)
        titik += [(x0, y0), (x0 + 10.16, y0)]
        dia += [0.8, 0.8]
    for _ in range(jumlah_via):
        titik.append((rng.uniform(3, lebar - 3), rng.uniform(3, tinggi - 3)))
        dia.append(0.4)
    xy = np.round(np.array(titik), 3)
    # buang titik yang berimpit
    _, idx = np.unique(np.round(xy, 2), axis=0, return_index=True)
    idx = np.sort(idx)
    return buat_instans(
        f"papan_contoh_{seed}",
        xy[idx],
        "mm",
        "Papan contoh sintetis",
        np.array(dia)[idx],
    )
