from mmas_pcb import sajian as S
from mmas_pcb.mmas import ParameterMMAS


def test_tabel_dasar():
    ins = S.muat_dataset("pcb442")
    df = S.tabel_dataset([ins])
    assert df.loc[0, "Jumlah lubang"] == 442 and df.loc[0, "Nilai optimum"] == 50778
    assert len(S.tabel_parameter(ParameterMMAS())) == 8


def test_jalankan_lalu_muat_dari_folder(tmp_path):
    p = ParameterMMAS(iterasi_maks=10)
    a = S.jalankan_atau_muat("pcb442", p, [1, 2], folder=tmp_path / "h")
    b = S.jalankan_atau_muat("pcb442", p, [1, 2], folder=tmp_path / "h")
    assert [r.panjang_terbaik for r in a] == [r.panjang_terbaik for r in b]
    assert list(S.tur_terbaik(a).tur_terbaik) == list(S.tur_terbaik(b).tur_terbaik)
    # parameter berbeda harus dijalankan ulang, bukan dimuat
    c = S.jalankan_atau_muat(
        "pcb442", ParameterMMAS(iterasi_maks=11), [1, 2], folder=tmp_path / "h"
    )
    assert c[0].parameter["iterasi_maks"] == 11

    ringkas = S.tabel_ringkasan({"pcb442": b})
    assert ringkas.loc[0, "Run"] == 2
    r0 = ringkas.loc[0]
    assert r0["Terbaik (min)"] <= r0["Median"] <= r0["Terburuk (maks)"]
    assert (
        r0["Akurasi terburuk (%)"]
        <= r0["Akurasi median (%)"]
        <= r0["Akurasi terbaik (%)"]
    )
    banding = S.tabel_perbandingan(b)
    assert list(banding["Algoritma"])[1:] == ["GA", "SA", "ACO"]
    assert "LULUS" in S.status_kriteria(b)


def test_simulasi_dan_animasi():
    ins = S.muat_dataset("pcb442")
    rute = S.daftar_rute(ins, None)
    assert list(rute) == ["Urutan asli", "Nearest neighbour"]
    tab = S.tabel_simulasi(ins, rute)
    assert tab.loc[1, "Hemat jarak vs urutan asli (%)"] > 50
    html = S.animasi_pengeboran(ins, rute, jumlah_frame=3)
    assert "<script" in html.data
