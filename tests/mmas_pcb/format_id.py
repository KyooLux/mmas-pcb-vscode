"""Format angka gaya Indonesia: titik pemisah ribuan, koma desimal."""

from __future__ import annotations


def angka(x: float, desimal: int = 0) -> str:
    teks = f"{x:,.{desimal}f}"
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


def persen(x: float, desimal: int = 2) -> str:
    return angka(x, desimal) + "%"
