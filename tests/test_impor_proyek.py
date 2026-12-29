import numpy as np
import pytest

from mmas_pcb.impor import impor_berkas, papan_contoh, parse_csv, parse_excellon
from mmas_pcb.mmas import MMAS, ParameterMMAS
from mmas_pcb.proyek import (
    ekspor_csv_rute,
    ekspor_excellon,
    ekspor_gcode,
    muat_preset,
    muat_rute,
    simpan_preset,
    simpan_rute,
)
from mmas_pcb.tsplib import buat_instans


def test_instans_mm_memakai_ketelitian_mikrometer():
    ins = buat_instans("uji", np.array([[0, 0], [3, 4], [6, 8], [0, 8]]), "mm")
    assert ins.jarak[0, 1] == 5000
    assert ins.panjang_mm(ins.jarak[0, 1]) == pytest.approx(5.0)


def test_parse_csv_dengan_judul_dan_koma_desimal():
    xy, dia = parse_csv("x;y;diameter\n1,5;2,5;0,8\n3;4;0,8\n5;6;1\n7;8;1\n")
    assert xy.shape == (4, 2) and xy[0, 0] == 1.5 and dia is not None and dia[2] == 1.0


def test_parse_excellon_desimal_dan_bulat():
    xy, dia = parse_excellon(
        "M48\nMETRIC,TZ\nT1C0.800\n%\nT1\nX10.0Y20.0\nX11.5Y21\nY22\nX1Y1\nM30\n"
    )
    assert xy.shape == (4, 2) and xy[2].tolist() == [11.5, 22.0] and dia[0] == 0.8
    xy, _ = parse_excellon(
        "M48\nINCH,TZ\nT1C0.0315\n%\nT1\nX010000Y020000\nX1Y2\nX3Y4\nX5Y6\nM30\n"
    )
    assert xy[0].tolist() == pytest.approx([25.4, 50.8])


def test_ekspor_impor_bolak_balik(tmp_path):
    p = papan_contoh(seed=1)
    r = MMAS(p, ParameterMMAS(iterasi_maks=20)).jalankan(1)
    ekspor_excellon(tmp_path / "a.drl", p, r.tur_terbaik)
    q = impor_berkas(tmp_path / "a.drl")
    assert q.dimensi == p.dimensi
    assert np.allclose(
        np.sort(q.koordinat, axis=0), np.sort(p.koordinat, axis=0), atol=1e-3
    )
    ekspor_gcode(tmp_path / "a.nc", p, r.tur_terbaik)
    teks = (tmp_path / "a.nc").read_text()
    assert teks.count("G1 Z") == p.dimensi and "M30" in teks
    ekspor_csv_rute(tmp_path / "a.csv", p, r.tur_terbaik)
    assert len((tmp_path / "a.csv").read_text().splitlines()) == p.dimensi + 1


def test_simpan_muat_rute_dan_preset(tmp_path):
    p = papan_contoh(seed=2)
    r = MMAS(p, ParameterMMAS(iterasi_maks=10)).jalankan(3)
    simpan_rute(
        tmp_path / "r.json", p, r.tur_terbaik, r.panjang_terbaik, r.parameter, 3
    )
    ins, tur, meta = muat_rute(tmp_path / "r.json")
    assert (tur == r.tur_terbaik).all()
    assert int(ins.jarak[tur, np.roll(tur, -1)].sum()) == r.panjang_terbaik
    assert meta["seed"] == 3
    simpan_preset(tmp_path / "p.json", ParameterMMAS(jumlah_semut=30, rho=0.9))
    q = muat_preset(tmp_path / "p.json")
    assert q.jumlah_semut == 30 and q.rho == 0.9
