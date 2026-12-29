from dataclasses import replace
from pathlib import Path

import pytest

from mmas_pcb.eksperimen import hitung_ringkasan, jalankan_eksperimen, simpan_hasil
from mmas_pcb.mmas import ParameterMMAS
from mmas_pcb.rekap import buat_rekap, muat_folder
from mmas_pcb.tsplib import baca_tsp

DATA = Path(__file__).resolve().parents[1] / "data" / "pcb442.tsp"


@pytest.fixture(scope="module")
def folder_hasil(tmp_path_factory):
    akar = tmp_path_factory.mktemp("hasil")
    instans = baca_tsp(DATA)
    p = ParameterMMAS(iterasi_maks=15)
    keluaran = {}
    for nama, param in (
        ("pcb442", p),
        ("pcb442_tanpa2opt", replace(p, pakai_2opt=False)),
    ):
        hasil = jalankan_eksperimen(DATA, param, seeds=[1, 2])
        simpan_hasil(hasil, akar / nama, instans)
        keluaran[nama] = (akar / nama, hasil)
    return akar, keluaran


def test_grafik_laporan_lengkap(folder_hasil):
    _, keluaran = folder_hasil
    folder, _ = keluaran["pcb442"]
    for nama in (
        "konvergensi.png",
        "konvergensi_run_terbaik.png",
        "sebaran_akurasi.png",
        "perbandingan.png",
        "rute_terbaik.png",
        "sebaran_lubang.png",
        "banding_urutan.png",
    ):
        assert (folder / nama).stat().st_size > 10_000, nama


def test_muat_folder_sama_dengan_ringkasan_asli(folder_hasil):
    _, keluaran = folder_hasil
    folder, hasil = keluaran["pcb442"]
    d = muat_folder(folder)
    asli = hitung_ringkasan(hasil)
    assert d.pakai_2opt
    assert d.ringkasan.terbaik == asli.terbaik
    assert d.ringkasan.rata2 == pytest.approx(asli.rata2)
    assert d.hasil[0].riwayat_terbaik == list(hasil[0].riwayat_terbaik)
    assert not muat_folder(keluaran["pcb442_tanpa2opt"][0]).pakai_2opt


def test_rekap_dan_ablasi(folder_hasil):
    akar, keluaran = folder_hasil
    berkas = buat_rekap([f for f, _ in keluaran.values()], akar / "rekap")
    for nama in (
        "rekap.csv",
        "rekap_perbandingan.png",
        "rekap_konvergensi.png",
        "ablasi_pcb442.png",
        "ablasi_konvergensi_pcb442.png",
    ):
        assert nama in berkas and berkas[nama].exists()
    baris = (akar / "rekap" / "rekap.csv").read_text(encoding="utf-8").splitlines()
    assert len(baris) == 3  # kepala + dua varian
