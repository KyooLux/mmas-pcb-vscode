"""Menjalankan eksperimen dari terminal.

Contoh:
    python -m mmas_pcb.cli data/pcb442.tsp --run 30 --iterasi 1000 --proses 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mmas_pcb.eksperimen import (
    bandingkan,
    hitung_ringkasan,
    jalankan_eksperimen,
    lulus_kriteria,
    simpan_hasil,
)
from mmas_pcb.format_id import angka
from mmas_pcb.mmas import ParameterMMAS
from mmas_pcb.pembanding import target_akurasi
from mmas_pcb.tsplib import baca_tsp


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Eksperimen MMAS terintegrasi 2-Opt pada instans TSPLIB"
    )
    ap.add_argument("tsp", help="Berkas .tsp, misalnya data/pcb442.tsp")
    ap.add_argument(
        "--run", type=int, default=30, help="Jumlah eksekusi independen (bawaan 30)"
    )
    ap.add_argument(
        "--seed-awal", type=int, default=1, help="Seed eksekusi pertama (bawaan 1)"
    )
    ap.add_argument("--iterasi", type=int, default=1000)
    ap.add_argument("--semut", type=int, default=25)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=0.8, help="Persistensi feromon")
    ap.add_argument("--kandidat", type=int, default=20)
    ap.add_argument(
        "--tanpa-2opt", action="store_true", help="Menjalankan MMAS tanpa 2-Opt"
    )
    ap.add_argument(
        "--batas-waktu",
        type=float,
        default=0.0,
        help="Batas waktu per eksekusi (detik)",
    )
    ap.add_argument(
        "--lanjut-setelah-optimum",
        action="store_true",
        help="Tidak berhenti meski nilai optimum sudah tercapai",
    )
    ap.add_argument("--proses", type=int, default=1, help="Jumlah eksekusi paralel")
    ap.add_argument(
        "--keluaran",
        default=None,
        help="Folder keluaran (bawaan hasil/<nama> atau hasil/<nama>_tanpa2opt)",
    )
    a = ap.parse_args(argv)

    instans = baca_tsp(a.tsp)
    p = ParameterMMAS(
        jumlah_semut=a.semut,
        alpha=a.alpha,
        beta=a.beta,
        rho=a.rho,
        iterasi_maks=a.iterasi,
        ukuran_kandidat=a.kandidat,
        pakai_2opt=not a.tanpa_2opt,
        batas_waktu=a.batas_waktu,
        berhenti_saat_optimum=not a.lanjut_setelah_optimum,
    )
    seeds = list(range(a.seed_awal, a.seed_awal + a.run))
    print(f"Instans {instans.nama}: {instans.dimensi} titik, optimum {instans.optimum}")
    print(f"Parameter: {p}")

    def kabar(r, selesai, total):
        ak = f"{r.akurasi:.3f}%" if r.akurasi is not None else "-"
        print(
            f"[{selesai:>2}/{total}] seed {r.seed:>3}  panjang {r.panjang_terbaik:>8}  "
            f"akurasi {ak}  iterasi {r.iterasi_ditemukan:>4}  {r.waktu_detik:7.1f} s",
            flush=True,
        )

    hasil = jalankan_eksperimen(a.tsp, p, seeds, proses=a.proses, kabar=kabar)
    rk = hitung_ringkasan(hasil)
    print("\nRingkasan")
    print(f"  Terbaik      : {angka(rk.terbaik)}")
    print(
        f"  Rata-rata    : {angka(rk.rata2, 2)} (simpangan baku {angka(rk.simpangan_baku, 2)})"
    )
    print(f"  Terburuk     : {angka(rk.terburuk)}")
    if rk.akurasi_terbaik is not None and rk.akurasi_rata2 is not None:
        print(
            f"  Akurasi      : terbaik {angka(rk.akurasi_terbaik, 3)}%, rata-rata {angka(rk.akurasi_rata2, 3)}%"
        )
    t = target_akurasi(rk.instans)
    if t is not None:
        print(
            f"  Target       : {angka(t, 2)}%  ->  {'LULUS' if lulus_kriteria(rk) else 'BELUM LULUS'}"
        )
        for b in bandingkan(rk):
            print(
                f"    vs {b.algoritma:<4} {angka(b.akurasi, 2)}%  selisih {angka(b.selisih_mmas, 2)} poin"
            )
    # Folder bawaan dipisah agar hasil tanpa 2-Opt tidak menimpa hasil utama
    nama_folder = instans.nama + ("_tanpa2opt" if a.tanpa_2opt else "")
    folder = Path(a.keluaran or Path("hasil") / nama_folder)
    berkas = simpan_hasil(hasil, folder, instans)
    print(f"\nKeluaran disimpan di {folder.resolve()} ({len(berkas)} berkas)")


if __name__ == "__main__":
    main()
