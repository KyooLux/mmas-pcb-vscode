import numpy as np

from mmas_pcb import analisis as A
from mmas_pcb import sajian as S
from mmas_pcb.mmas import ParameterMMAS


def test_tur_optimal_resmi_pcb442_tepat_50778():
    ins = S.muat_dataset("pcb442")
    opt = A.baca_tur_opt(S.FOLDER_DATA / "pcb442.opt.tour")
    assert len(opt) == 442
    assert int(ins.jarak[opt, np.roll(opt, -1)].sum()) == 50778
    tab = A.verifikasi_program(ins, S.FOLDER_DATA / "pcb442.opt.tour")
    assert set(tab["Status"]) == {"LULUS"}


def test_statistik_dan_kekuatan(tmp_path):
    p = ParameterMMAS(iterasi_maks=15)
    h = S.jalankan_atau_muat("pcb442", p, [1, 2, 3], folder=tmp_path / "a")
    t = S.jalankan_atau_muat(
        "pcb442",
        ParameterMMAS(iterasi_maks=15, pakai_2opt=False),
        [1, 2, 3],
        folder=tmp_path / "b",
    )
    k = A.tabel_kekuatan({"pcb442": h})
    assert list(k["Ukuran MMAS + 2-Opt"]) == [
        "Terbaik",
        "Median",
        "Rata-rata",
        "Terburuk",
    ]
    u = A.uji_terhadap_target({"pcb442": h})
    assert u.loc[0, "IK 95% bawah (%)"] <= u.loc[0, "Rata-rata akurasi (%)"]
    assert u.loc[0, "Jenis uji"].startswith("Wilcoxon satu sampel")
    ab = A.uji_ablasi(h, t)
    assert ab.loc[0, "Ukuran efek A12"] == 1.0
    assert ab.loc[0, "Jenis uji"].startswith("Mann-Whitney U dua sampel")
    assert A.format_p(1e-9) == "< 0,001"
    kon = A.tabel_konsistensi({"pcb442": h})
    assert kon.loc[0, "Peran"] == "Pembanding"
    assert kon.loc[0, "IK 95% bawah (%)"] <= kon.loc[0, "Rata-rata akurasi (%)"]
    assert kon.loc[0, "Koefisien variasi (%)"] >= 0

    # Pembanding hanya pcb442; pcb1173 dan pcb3038 untuk uji konsistensi
    from mmas_pcb.pembanding import (
        INSTANS_KONSISTENSI,
        daftar_pembanding,
        target_akurasi,
    )

    assert {p.algoritma for p in daftar_pembanding("pcb442")} == {"GA", "SA", "ACO"}
    for nama in INSTANS_KONSISTENSI:
        assert daftar_pembanding(nama) == []
        assert target_akurasi(nama) is None


def test_efek_2opt_menghapus_persilangan():
    ins = S.muat_dataset("pcb442")
    sebelum, sesudah = A.efek_2opt(ins, ParameterMMAS())
    assert A.jumlah_persilangan(ins, sesudah) < A.jumlah_persilangan(ins, sebelum)


def test_sensitivitas_kecil(tmp_path):
    df = A.jalankan_sensitivitas(
        "pcb442",
        ParameterMMAS(iterasi_maks=5),
        [1],
        folder=tmp_path,
        nilai={"rho": [0.5, 0.8]},
    )
    assert list(df["Bawaan"]) == ["", "Ya"]
    assert A.gambar_sensitivitas(df) is not None


def test_info_lingkungan():
    info = A.info_lingkungan()
    assert info["Python"] and info["Prosesor"]
