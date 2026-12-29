from pathlib import Path

import pytest

from mmas_pcb.eksperimen import (
    bandingkan,
    hitung_ringkasan,
    jalankan_eksperimen,
    lulus_kriteria,
    simpan_hasil,
)
from mmas_pcb.mmas import MMAS, ParameterMMAS, frekuensi_global_best
from mmas_pcb.pembanding import target_akurasi
from mmas_pcb.tsplib import baca_tsp, panjang_tur, tur_valid

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def pcb442():
    return baca_tsp(DATA / "pcb442.tsp")


def test_parameter_tidak_valid_ditolak():
    with pytest.raises(ValueError):
        ParameterMMAS(rho=1.0).validasi()
    with pytest.raises(ValueError):
        ParameterMMAS(jumlah_semut=0).validasi()


def test_batas_feromon_sesuai_persamaan(pcb442):
    m = MMAS(pcb442, ParameterMMAS(rho=0.8))
    tau_min, tau_max = m.batas_feromon(50000)
    assert tau_max == pytest.approx(1 / (0.2 * 50000))
    assert tau_min == pytest.approx(tau_max / (2 * 442))


def test_jadwal_global_best():
    assert frekuensi_global_best(10) == 0
    assert frekuensi_global_best(50) == 5
    assert frekuensi_global_best(100) == 3
    assert frekuensi_global_best(200) == 2
    assert frekuensi_global_best(400) == 1


def test_eksekusi_valid_dan_konsisten(pcb442):
    r = MMAS(pcb442, ParameterMMAS(iterasi_maks=30)).jalankan(seed=1)
    assert tur_valid(r.tur_terbaik, pcb442.dimensi)
    assert r.panjang_terbaik == panjang_tur(r.tur_terbaik, pcb442.jarak)
    assert r.panjang_terbaik >= pcb442.optimum
    # riwayat terbaik sejauh ini tidak pernah naik
    assert all(a >= b for a, b in zip(r.riwayat_terbaik, r.riwayat_terbaik[1:]))
    assert r.akurasi == pytest.approx(100 - (r.panjang_terbaik - 50778) / 50778 * 100)


def test_seed_sama_hasil_sama(pcb442):
    p = ParameterMMAS(iterasi_maks=15)
    a = MMAS(pcb442, p).jalankan(seed=5)
    b = MMAS(pcb442, p).jalankan(seed=5)
    assert a.panjang_terbaik == b.panjang_terbaik
    assert list(a.tur_terbaik) == list(b.tur_terbaik)


def test_eksperimen_ringkasan_dan_keluaran(tmp_path, pcb442):
    p = ParameterMMAS(iterasi_maks=10)
    hasil = jalankan_eksperimen(DATA / "pcb442.tsp", p, seeds=[1, 2, 3])
    rk = hitung_ringkasan(hasil)
    assert rk.jumlah_eksekusi == 3
    assert rk.terbaik <= rk.rata2 <= rk.terburuk
    assert len(bandingkan(rk)) == 3
    assert target_akurasi("pcb442") == pytest.approx(92.868, abs=1e-3)
    assert lulus_kriteria(rk) in (True, False)
    berkas = simpan_hasil(hasil, tmp_path, pcb442)
    for nama in (
        "hasil_per_run",
        "konvergensi",
        "ringkasan",
        "perbandingan",
        "parameter",
        "tur_terbaik",
    ):
        assert berkas[nama].exists()
