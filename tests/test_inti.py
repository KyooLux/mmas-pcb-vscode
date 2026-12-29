from pathlib import Path

import numpy as np
import pytest

from mmas_pcb import inti
from mmas_pcb.tsplib import baca_tsp, panjang_tur, tur_valid

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def pcb442():
    ins = baca_tsp(DATA / "pcb442.tsp")
    return ins, inti.daftar_kandidat(ins.jarak, 20)


def test_daftar_kandidat_terurut_dan_tanpa_diri_sendiri(pcb442):
    ins, kand = pcb442
    assert kand.shape == (442, 20)
    for i in (0, 100, 441):
        assert i not in kand[i]
        d = ins.jarak[i, kand[i]]
        assert np.all(d[:-1] <= d[1:])


def test_panjang_tur_numba_sama_dengan_numpy(pcb442):
    ins, _ = pcb442
    tur = np.random.default_rng(3).permutation(ins.dimensi)
    assert inti.panjang_tur(tur, ins.jarak) == panjang_tur(tur, ins.jarak)


def test_bangun_tur_selalu_valid(pcb442):
    ins, kand = pcb442
    inti.atur_seed(7)
    eta = 1.0 / np.maximum(ins.jarak, 1)
    info = inti.hitung_info_pilihan(np.ones_like(eta), eta**2, 1.0)
    for awal in (0, 10, 441):
        tur = inti.bangun_tur(info, kand, awal)
        assert tur_valid(tur, ins.dimensi)
        assert tur[0] == awal


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dua_opt_tidak_pernah_memperpanjang_dan_tur_tetap_valid(pcb442, seed):
    ins, kand = pcb442
    inti.atur_seed(seed)
    tur = np.random.default_rng(seed).permutation(ins.dimensi).astype(np.int64)
    sebelum = panjang_tur(tur, ins.jarak)
    inti.dua_opt(tur, ins.jarak, kand)
    sesudah = panjang_tur(tur, ins.jarak)
    assert tur_valid(tur, ins.dimensi)
    assert sesudah < sebelum


def test_dua_opt_menghapus_persilangan_sederhana():
    # Persegi dengan urutan bersilangan 0-2-1-3 harus menjadi keliling 40
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    from mmas_pcb.tsplib import matriks_jarak_euc2d

    d = matriks_jarak_euc2d(xy)
    kand = inti.daftar_kandidat(d, 3)
    tur = np.array([0, 2, 1, 3], dtype=np.int64)
    inti.dua_opt(tur, d, kand)
    assert panjang_tur(tur, d) == 40


def test_perbarui_feromon_menghormati_batas():
    n = 5
    tau = np.full((n, n), 0.5)
    tur = np.arange(n, dtype=np.int64)
    inti.perbarui_feromon(tau, tur, 1.0, 0.8, 0.1, 0.6)
    assert tau.min() >= 0.1 - 1e-12
    assert tau.max() <= 0.6 + 1e-12
    # sisi pada tur: 0,8*0,5 + 1 = 1,4 -> dibatasi 0,6 ; sisi lain: 0,4
    assert tau[0, 1] == pytest.approx(0.6)
    assert tau[0, 2] == pytest.approx(0.4)
