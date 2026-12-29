"""Rekap lintas dataset dan uji ablasi 2-Opt dari folder hasil eksperimen.

Setiap folder adalah keluaran `python -m mmas_pcb.cli` (berisi
hasil_per_run.csv, konvergensi.csv, dan parameter.json). Modul ini tidak
menjalankan ulang MMAS, hanya membaca berkas yang sudah tersimpan, sehingga
grafik rekap selalu konsisten dengan angka pada tabel Bab V.

Contoh:
    python -m mmas_pcb.rekap hasil/pcb442 hasil/pcb1173 hasil/pcb3038
    python -m mmas_pcb.rekap hasil/pcb442 hasil/pcb442_tanpa2opt
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from mmas_pcb.eksperimen import Ringkasan, hitung_ringkasan, lulus_kriteria
from mmas_pcb.format_id import angka
from mmas_pcb.mmas import HasilEksekusi
from mmas_pcb.pembanding import target_akurasi
from mmas_pcb.tsplib import NILAI_OPTIMUM


@dataclass
class FolderHasil:
    folder: Path
    instans: str
    pakai_2opt: bool
    hasil: List[HasilEksekusi]
    ringkasan: Ringkasan

    @property
    def varian(self) -> str:
        return "MMAS + 2-Opt" if self.pakai_2opt else "MMAS tanpa 2-Opt"


def muat_folder(folder: str | Path) -> FolderHasil:
    """Membaca kembali hasil eksperimen yang tersimpan di satu folder."""
    folder = Path(folder)
    for nama in ("parameter.json", "hasil_per_run.csv"):
        if not (folder / nama).exists():
            raise FileNotFoundError(f"{folder / nama} tidak ditemukan.")
    info = json.loads((folder / "parameter.json").read_text(encoding="utf-8"))
    instans = info["instans"]
    param = info.get("parameter") or {}
    optimum = NILAI_OPTIMUM.get(instans)

    riwayat: Dict[str, List[int]] = {}
    p_konv = folder / "konvergensi.csv"
    if p_konv.exists():
        with p_konv.open(encoding="utf-8") as f:
            baris = list(csv.reader(f))
        kepala = baris[0][1:]
        kolom = list(zip(*[b[1:] for b in baris[1:]])) if len(baris) > 1 else []
        for k, nilai in zip(kepala, kolom):
            riwayat[k.replace("seed_", "")] = [int(float(v)) for v in nilai if v]

    hasil: List[HasilEksekusi] = []
    with (folder / "hasil_per_run.csv").open(encoding="utf-8") as f:
        for b in csv.DictReader(f):
            seed = int(b["seed"])
            panjang = int(float(b["panjang_tur"]))
            hasil.append(
                HasilEksekusi(
                    nama_instans=instans,
                    seed=seed,
                    panjang_terbaik=panjang,
                    tur_terbaik=np.zeros(0, dtype=np.int64),
                    iterasi_ditemukan=int(b["iterasi_ditemukan"]),
                    iterasi_dijalankan=int(b["iterasi_dijalankan"]),
                    waktu_detik=float(b["waktu_detik"]),
                    riwayat_terbaik=riwayat.get(str(seed), [panjang]),
                    optimum=optimum,
                    parameter=param,
                )
            )
    if not hasil:
        raise ValueError(f"{folder} tidak memuat hasil eksekusi.")
    return FolderHasil(
        folder=folder,
        instans=instans,
        pakai_2opt=bool(param.get("pakai_2opt", True)),
        hasil=hasil,
        ringkasan=hitung_ringkasan(hasil),
    )


def _urut_dataset(nama: str) -> tuple:
    angka_saja = "".join(c for c in nama if c.isdigit())
    return (int(angka_saja) if angka_saja else 0, nama)


def buat_rekap(
    folder_hasil: Sequence[str | Path], keluaran: str | Path
) -> Dict[str, Path]:
    """Menyusun tabel dan grafik rekap dari beberapa folder hasil."""
    from mmas_pcb import grafik

    data = [muat_folder(f) for f in folder_hasil]
    data.sort(key=lambda d: (_urut_dataset(d.instans), not d.pakai_2opt))
    keluaran = Path(keluaran)
    keluaran.mkdir(parents=True, exist_ok=True)
    berkas: Dict[str, Path] = {}

    # Tabel rekap
    kolom = [
        "dataset",
        "varian",
        "jumlah_run",
        "optimum",
        "terbaik_min",
        "median",
        "rata_rata",
        "terburuk_maks",
        "simpangan_baku",
        "akurasi_terbaik",
        "akurasi_median",
        "akurasi_rata_rata",
        "akurasi_terburuk",
        "simpangan_baku_akurasi",
        "mencapai_optimum",
        "waktu_rata_rata_detik",
        "target_akurasi",
        "lulus_kriteria",
        "folder",
    ]
    baris = []
    for d in data:
        rk = d.ringkasan
        target = target_akurasi(rk.instans) if d.pakai_2opt else None
        lulus = lulus_kriteria(rk) if d.pakai_2opt else None
        baris.append(
            [
                rk.instans,
                d.varian,
                rk.jumlah_eksekusi,
                rk.optimum,
                rk.terbaik,
                round(rk.median, 2),
                round(rk.rata2, 2),
                rk.terburuk,
                round(rk.simpangan_baku, 2),
                _bulat(rk.akurasi_terbaik),
                _bulat(rk.akurasi_median),
                _bulat(rk.akurasi_rata2),
                _bulat(rk.akurasi_terburuk),
                _bulat(rk.simpangan_baku_akurasi),
                rk.jumlah_mencapai_optimum,
                round(rk.waktu_rata2, 3),
                _bulat(target),
                "" if lulus is None else lulus,
                str(d.folder),
            ]
        )
    p = keluaran / "rekap.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kolom)
        w.writerows(baris)
    berkas["rekap.csv"] = p
    try:
        berkas["rekap.xlsx"] = _simpan_excel(kolom, baris, keluaran / "rekap.xlsx")
    except ImportError:
        pass

    utama = [d for d in data if d.pakai_2opt]
    gambar = {}
    with grafik.gaya_laporan():
        if utama:
            gambar["rekap_perbandingan.png"] = grafik.gambar_rekap_perbandingan(
                [d.ringkasan for d in utama]
            )
            gambar["rekap_konvergensi.png"] = grafik.gambar_rekap_konvergensi(
                {d.instans: d.hasil for d in utama}
            )
        for d in utama:
            tanpa = next(
                (x for x in data if x.instans == d.instans and not x.pakai_2opt), None
            )
            if tanpa is None:
                continue
            gambar[f"ablasi_{d.instans}.png"] = grafik.gambar_ablasi(
                d.instans, d.hasil, tanpa.hasil
            )
            gambar[f"ablasi_konvergensi_{d.instans}.png"] = (
                grafik.gambar_ablasi_konvergensi(d.instans, d.hasil, tanpa.hasil)
            )
        for nama, fig in gambar.items():
            path = keluaran / nama
            fig.savefig(path, dpi=grafik.DPI_LAPORAN, bbox_inches="tight")
            berkas[nama] = path
    return berkas


def _bulat(x: Optional[float]) -> object:
    return "" if x is None else round(x, 4)


def _simpan_excel(kolom: List[str], baris: List[list], path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Rekap"
    ws.append([k.replace("_", " ").capitalize() for k in kolom])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="D9D9D9")
    for b in baris:
        ws.append(b)
    for i, k in enumerate(kolom, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = max(12, len(k) + 2)
    wb.save(path)
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Rekap lintas dataset dan ablasi 2-Opt dari folder hasil"
    )
    ap.add_argument("folder", nargs="+", help="Folder hasil, misalnya hasil/pcb442")
    ap.add_argument("--keluaran", default="hasil/rekap", help="Folder keluaran rekap")
    a = ap.parse_args(argv)
    berkas = buat_rekap(a.folder, a.keluaran)
    for f in a.folder:
        d = muat_folder(f)
        rk = d.ringkasan
        ak = (
            "-"
            if rk.akurasi_terbaik is None
            else f"{angka(rk.akurasi_terbaik, 3)}% / {angka(rk.akurasi_rata2 or 0, 3)}%"
        )
        print(
            f"  {rk.instans:<9} {d.varian:<17} {rk.jumlah_eksekusi:>3} run  "
            f"terbaik {angka(rk.terbaik):>9}  akurasi terbaik/rata-rata {ak}"
        )
    print(f"\n{len(berkas)} berkas rekap disimpan di {Path(a.keluaran).resolve()}")
    for nama in berkas:
        print(f"  - {nama}")


if __name__ == "__main__":
    main()
