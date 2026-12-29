from pathlib import Path

import numpy as np
import pytest

from mmas_pcb.tsplib import (
    akurasi_persen,
    baca_tsp,
    gap_persen,
    matriks_jarak_euc2d,
    nint,
    panjang_tur,
    tur_valid,
)

DATA = Path(__file__).resolve().parent.parent / "data"


def test_nint_membulatkan_setengah_ke_atas():
    # TSPLIB: nint(x) = (int)(x + 0.5); np.rint akan menghasilkan 2 untuk 2.5
    assert nint(np.array([2.5]))[0] == 3
    assert nint(np.array([2.49]))[0] == 2
    assert nint(np.array([0.5]))[0] == 1


def test_jarak_euc2d_segitiga_3_4_5():
    d = matriks_jarak_euc2d(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert d[0, 1] == 5 and d[1, 0] == 5 and d[0, 0] == 0


def test_jarak_simetris_dan_bilangan_bulat():
    ins = baca_tsp(DATA / "pcb442.tsp")
    assert ins.jarak.dtype == np.int64
    assert np.array_equal(ins.jarak, ins.jarak.T)


@pytest.mark.parametrize(
    "nama,n,opt",
    [("pcb442", 442, 50778), ("pcb1173", 1173, 56892), ("pcb3038", 3038, 137694)],
)
def test_baca_dataset(nama, n, opt):
    ins = baca_tsp(DATA / f"{nama}.tsp")
    assert ins.nama == nama
    assert ins.dimensi == n
    assert ins.koordinat.shape == (n, 2)
    assert ins.optimum == opt
    assert "Drilling problem" in ins.komentar


def test_panjang_tur_persegi():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    d = matriks_jarak_euc2d(xy)
    assert panjang_tur(np.array([0, 1, 2, 3]), d) == 40
    assert panjang_tur(np.array([0, 2, 1, 3]), d) == 10 + 14 + 10 + 14


def test_tur_valid():
    assert tur_valid(np.array([2, 0, 1]), 3)
    assert not tur_valid(np.array([0, 0, 1]), 3)
    assert not tur_valid(np.array([0, 1]), 3)


def test_gap_dan_akurasi():
    # Contoh perhitungan galat dan akurasi (Persamaan II-13 dan II-14)
    assert gap_persen(169782, 137694) == pytest.approx(23.3038, abs=1e-4)
    assert akurasi_persen(169782, 137694) == pytest.approx(76.6962, abs=1e-4)
    assert akurasi_persen(50778, 50778) == 100.0


def test_tipe_jarak_lain_ditolak(tmp_path):
    p = tmp_path / "x.tsp"
    p.write_text(
        "NAME : x\nTYPE : TSP\nDIMENSION : 2\nEDGE_WEIGHT_TYPE : GEO\nNODE_COORD_SECTION\n1 0 0\n2 1 1\nEOF\n"
    )
    with pytest.raises(ValueError):
        baca_tsp(p)
