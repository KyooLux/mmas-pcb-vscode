"""Menyimpan dan memuat hasil optimasi, preset parameter, serta ekspor program bor.

Catatan penting: MMAS bukan model pembelajaran mesin. Tidak ada "model hasil
training" yang dapat dipakai untuk papan lain. Setiap papan dioptimasi sendiri,
dan yang disimpan untuk diterapkan ke mesin bor adalah RUTE (urutan lubang)
hasil optimasi papan tersebut, beserta parameter yang menghasilkannya.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from mmas_pcb.mmas import ParameterMMAS
from mmas_pcb.tsplib import InstansTSP

VERSI_FORMAT = 1


# --------------------------------------------------------------- rute
def simpan_rute(
    path: str | Path,
    instans: InstansTSP,
    tur: np.ndarray,
    panjang: int,
    parameter: Optional[dict] = None,
    seed: Optional[int] = None,
) -> Path:
    """Menyimpan papan dan rute hasil optimasi ke berkas .json."""
    path = Path(path)
    data = {
        "format": "mmas-pcb-rute",
        "versi": VERSI_FORMAT,
        "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"),
        "papan": {
            "nama": instans.nama,
            "komentar": instans.komentar,
            "satuan": instans.satuan,
            "mm_per_unit": instans.mm_per_unit,
            "skala_jarak": instans.skala_jarak,
            "optimum": instans.optimum,
            "koordinat": np.round(instans.koordinat, 6).tolist(),
            "diameter": (
                None
                if instans.diameter is None
                else np.round(instans.diameter, 4).tolist()
            ),
        },
        "rute": {
            "urutan": [int(i) for i in tur],
            "panjang_jarak": int(panjang),
            "panjang_satuan": instans.panjang_dalam_satuan(panjang),
            "panjang_mm": instans.panjang_mm(panjang),
        },
        "algoritma": "MAX-MIN Ant System + 2-Opt",
        "parameter": parameter,
        "seed": seed,
    }
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def muat_rute(path: str | Path) -> Tuple[InstansTSP, np.ndarray, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "mmas-pcb-rute":
        raise ValueError("Berkas bukan rute MMAS-PCB.")
    p = data["papan"]
    xy = np.array(p["koordinat"], dtype=np.float64)
    instans = InstansTSP(
        nama=p["nama"],
        komentar=p.get("komentar", "-"),
        dimensi=len(xy),
        tipe_jarak="EUC_2D",
        koordinat=xy,
        optimum=p.get("optimum"),
        satuan=p.get("satuan", "mm"),
        mm_per_unit=p.get("mm_per_unit", 1.0),
        skala_jarak=p.get("skala_jarak", 1.0),
        diameter=None if p.get("diameter") is None else np.array(p["diameter"]),
    )
    tur = np.array(data["rute"]["urutan"], dtype=np.int64)
    if sorted(tur.tolist()) != list(range(len(xy))):
        raise ValueError("Urutan rute pada berkas tidak valid.")
    return instans, tur, data


# ------------------------------------------------------------- preset
def simpan_preset(path: str | Path, parameter: ParameterMMAS) -> Path:
    path = Path(path)
    path.write_text(
        json.dumps(
            {"format": "mmas-pcb-preset", "parameter": asdict(parameter)}, indent=2
        ),
        encoding="utf-8",
    )
    return path


def muat_preset(path: str | Path) -> ParameterMMAS:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "mmas-pcb-preset":
        raise ValueError("Berkas bukan preset parameter MMAS-PCB.")
    p = ParameterMMAS(**data["parameter"])
    p.validasi()
    return p


# ------------------------------------------------------ program bor
def koordinat_mm(instans: InstansTSP) -> np.ndarray:
    return instans.koordinat * instans.mm_per_unit


def ekspor_gcode(
    path: str | Path,
    instans: InstansTSP,
    tur: np.ndarray,
    z_aman: float = 2.0,
    kedalaman: float = 1.8,
    laju_turun: float = 60.0,
    putaran: int = 10000,
) -> Path:
    """G-code (mm, koordinat absolut) yang mengebor lubang sesuai urutan rute.

    Nilai bawaan bersifat umum; sesuaikan dengan mesin CNC dan ketebalan PCB
    sebelum dipakai. Selalu uji dulu di simulator G-code atau tanpa mata bor.
    """
    xy = koordinat_mm(instans)
    baris = [
        f"( MMAS + 2-Opt | {instans.nama} | {len(tur)} lubang )",
        f"( Panjang lintasan {instans.panjang_mm(_panjang(instans, tur)):.2f} mm )",
        "G21 (mm)",
        "G90 (koordinat absolut)",
        f"G0 Z{z_aman:.3f}",
        f"M3 S{putaran}",
        "G4 P2",
    ]
    for i in tur:
        x, y = xy[i]
        baris += [
            f"G0 X{x:.3f} Y{y:.3f}",
            f"G1 Z{-kedalaman:.3f} F{laju_turun:.0f}",
            f"G0 Z{z_aman:.3f}",
        ]
    baris += ["M5", "G0 X0 Y0", "M30"]
    path = Path(path)
    path.write_text("\n".join(baris) + "\n", encoding="utf-8")
    return path


def ekspor_excellon(path: str | Path, instans: InstansTSP, tur: np.ndarray) -> Path:
    """Berkas Excellon (METRIC, desimal) dengan lubang terurut sesuai rute.

    Bila papan memakai beberapa diameter mata bor, lubang dikelompokkan per
    mata bor dengan tetap mempertahankan urutan rute di dalam setiap kelompok.
    """
    xy = koordinat_mm(instans)
    dia = instans.diameter if instans.diameter is not None else np.full(len(xy), 0.8)
    dia = np.where(dia > 0, dia, 0.8)
    ukuran = sorted(set(np.round(dia, 3).tolist()))
    nomor = {d: i + 1 for i, d in enumerate(ukuran)}
    baris = ["M48", "; MMAS + 2-Opt, lubang terurut sesuai rute", "METRIC,TZ", "FMAT,2"]
    baris += [f"T{nomor[d]}C{d:.3f}" for d in ukuran]
    baris += ["%", "G90", "G05"]
    for d in ukuran:
        baris.append(f"T{nomor[d]}")
        for i in tur:
            if round(float(dia[i]), 3) == d:
                baris.append(f"X{xy[i, 0]:.3f}Y{xy[i, 1]:.3f}")
    baris.append("M30")
    path = Path(path)
    path.write_text("\n".join(baris) + "\n", encoding="utf-8")
    return path


def ekspor_csv_rute(path: str | Path, instans: InstansTSP, tur: np.ndarray) -> Path:
    xy = koordinat_mm(instans)
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["urutan", "nomor_lubang", "x_mm", "y_mm", "jarak_dari_sebelumnya_mm"]
        )
        sebelum = None
        for k, i in enumerate(tur, 1):
            j = 0.0 if sebelum is None else float(np.hypot(*(xy[i] - xy[sebelum])))
            w.writerow(
                [
                    k,
                    int(i) + 1,
                    round(float(xy[i, 0]), 4),
                    round(float(xy[i, 1]), 4),
                    round(j, 4),
                ]
            )
            sebelum = i
    return path


def _panjang(instans: InstansTSP, tur: np.ndarray) -> int:
    t = np.asarray(tur)
    return int(instans.jarak[t, np.roll(t, -1)].sum())
