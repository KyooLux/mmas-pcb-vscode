"""Ekstraksi koordinat lubang bor dari berkas desain KiCad (.kicad_pcb) menjadi CSV.

Skrip ini dipakai untuk menyiapkan tiga data uji PCB modern di folder ``data``
(esp32_evb.csv, lpddr4_test_board.csv, rdimm_ddr5_tester.csv). Yang diambil adalah
setiap lubang yang dibor pada papan:

* *via* (lubang penghubung antarlapisan),
* pad *through-hole* (``thru_hole``), dan
* lubang tanpa lapisan tembaga (``np_thru_hole``), misalnya lubang pemasangan.

Pad pada footprint dinyatakan relatif terhadap posisi dan sudut putar footprint, sehingga
koordinatnya diputar dan digeser ke koordinat papan. Lubang dengan posisi sama persis hanya
diambil sekali. Hasil akhirnya digeser agar koordinat terkecil bernilai 0 dan sumbu y dibalik
(KiCad memakai sumbu y ke bawah), sehingga papan tampak seperti dilihat dari atas.

Keluaran berupa CSV dengan kolom ``x``, ``y``, dan ``d`` (diameter mata bor), semuanya dalam
milimeter, dan dapat langsung dibaca oleh ``mmas_pcb.impor.impor_berkas``.

Cara pakai::

    python tools/ekstrak_kicad.py papan.kicad_pcb data/papan.csv

Skrip ini hanya memakai pustaka standar Python dan tidak menjadi bagian dari paket ``mmas_pcb``.
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path

_TOKEN = re.compile(r'\(|\)|"(?:\\.|[^"\\])*"|[^\s()]+')


def _parse(teks: str) -> list:
    """Ubah teks S-expression KiCad menjadi list bersarang."""
    tumpukan: list[list] = [[]]
    for t in _TOKEN.findall(teks):
        if t == "(":
            tumpukan.append([])
        elif t == ")":
            simpul = tumpukan.pop()
            tumpukan[-1].append(simpul)
        else:
            tumpukan[-1].append(t[1:-1] if t.startswith('"') else t)
    return tumpukan[0][0]


def _anak(simpul: list, nama: str) -> list | None:
    for c in simpul[1:]:
        if isinstance(c, list) and c and c[0] == nama:
            return c
    return None


def _anak_semua(simpul: list, nama: str) -> list[list]:
    return [c for c in simpul[1:] if isinstance(c, list) and c and c[0] == nama]


def baca_lubang(path: str | Path) -> list[tuple[float, float, float, str]]:
    """Daftar (x, y, diameter, jenis) setiap lubang bor pada berkas .kicad_pcb."""
    akar = _parse(Path(path).read_text(encoding="utf8"))
    lubang: list[tuple[float, float, float, str]] = []

    for v in _anak_semua(akar, "via"):
        at, dr = _anak(v, "at"), _anak(v, "drill")
        if at and dr:
            lubang.append((float(at[1]), float(at[2]), float(dr[1]), "via"))

    # "footprint" untuk KiCad 6 ke atas, "module" untuk KiCad 5 ke bawah
    for fp in _anak_semua(akar, "footprint") + _anak_semua(akar, "module"):
        at = _anak(fp, "at")
        if at is None:
            continue
        X, Y = float(at[1]), float(at[2])
        sudut = math.radians(float(at[3]) if len(at) > 3 else 0.0)
        c, s = math.cos(sudut), math.sin(sudut)
        for pad in _anak_semua(fp, "pad"):
            jenis = pad[2] if len(pad) > 2 else ""
            if jenis not in ("thru_hole", "np_thru_hole"):
                continue
            pat, dr = _anak(pad, "at"), _anak(pad, "drill")
            if not pat or not dr:
                continue
            px, py = float(pat[1]), float(pat[2])
            # sumbu y KiCad mengarah ke bawah; sudut positif berlawanan arah jarum jam di layar
            x = X + px * c + py * s
            y = Y - px * s + py * c
            nilai = [t for t in dr[1:] if not isinstance(t, list)]
            if nilai and nilai[0] == "oval":
                diameter = float(nilai[1])  # lubang lonjong: ambil ukuran pertama
            else:
                diameter = float(nilai[0]) if nilai else 0.0
            lubang.append((x, y, diameter, "pad" if jenis == "thru_hole" else "npth"))
    return lubang


def ke_csv(lubang: list[tuple[float, float, float, str]], tujuan: str | Path) -> int:
    """Simpan lubang ke CSV (x, y, d dalam mm) setelah dibuang duplikat, digeser, dan y dibalik."""
    unik: dict[tuple[float, float], tuple[float, float, float]] = {}
    for x, y, d, _ in lubang:
        unik.setdefault((round(x, 4), round(y, 4)), (x, y, d))
    data = list(unik.values())
    x_min = min(x for x, _, _ in data)
    y_maks = max(y for _, y, _ in data)
    with open(tujuan, "w", encoding="utf8", newline="\n") as f:
        f.write("x,y,d\n")
        for x, y, d in data:
            f.write(f"{x - x_min:.4f},{y_maks - y:.4f},{d:.4f}\n")
    return len(data)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Ekstraksi koordinat lubang bor dari berkas .kicad_pcb ke CSV"
    )
    ap.add_argument("masukan", help="berkas desain KiCad (.kicad_pcb)")
    ap.add_argument("keluaran", help="berkas CSV tujuan, misalnya data/papan.csv")
    arg = ap.parse_args()
    lubang = baca_lubang(arg.masukan)
    jumlah = ke_csv(lubang, arg.keluaran)
    rincian = Counter(j for *_, j in lubang)
    print(
        f"{jumlah} lubang disimpan ke {arg.keluaran} "
        f"(via {rincian['via']}, pad {rincian['pad']}, tanpa tembaga {rincian['npth']}; "
        f"{len(lubang) - jumlah} duplikat dibuang)"
    )


if __name__ == "__main__":
    main()
