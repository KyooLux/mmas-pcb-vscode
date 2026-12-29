"""Fungsi inti MMAS dan 2-Opt yang dipercepat dengan Numba.

Seluruh fungsi di sini bekerja pada larik NumPy agar dapat dikompilasi
oleh Numba. Bilangan acak memakai generator internal Numba yang di-seed
melalui `atur_seed`, sehingga setiap eksekusi dapat direproduksi.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def atur_seed(seed: int) -> None:
    """Mengatur seed generator bilangan acak milik Numba."""
    np.random.seed(seed)


@njit(cache=True)
def daftar_kandidat(jarak: np.ndarray, k: int) -> np.ndarray:
    """k titik terdekat untuk setiap titik, terurut dari yang paling dekat."""
    n = jarak.shape[0]
    k = min(k, n - 1)
    hasil = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        urut = np.argsort(jarak[i])
        h = 0
        for j in urut:
            if j == i:
                continue
            hasil[i, h] = j
            h += 1
            if h == k:
                break
    return hasil


@njit(cache=True)
def panjang_tur(tur: np.ndarray, jarak: np.ndarray) -> np.int64:
    """Panjang tur tertutup (Persamaan II-1)."""
    n = tur.shape[0]
    total = np.int64(0)
    for i in range(n - 1):
        total += jarak[tur[i], tur[i + 1]]
    total += jarak[tur[n - 1], tur[0]]
    return total


@njit(cache=True)
def tur_nearest_neighbour(jarak: np.ndarray, awal: int) -> np.ndarray:
    """Tur tetangga terdekat, dipakai untuk memperkirakan feromon awal."""
    n = jarak.shape[0]
    dikunjungi = np.zeros(n, dtype=np.bool_)
    tur = np.empty(n, dtype=np.int64)
    tur[0] = awal
    dikunjungi[awal] = True
    for s in range(1, n):
        cur = tur[s - 1]
        terbaik = -1
        dmin = np.iinfo(np.int64).max
        for j in range(n):
            if not dikunjungi[j] and jarak[cur, j] < dmin:
                dmin = jarak[cur, j]
                terbaik = j
        tur[s] = terbaik
        dikunjungi[terbaik] = True
    return tur


@njit(cache=True)
def hitung_info_pilihan(
    tau: np.ndarray, eta_beta: np.ndarray, alpha: float
) -> np.ndarray:
    """Nilai [tau]^alpha * [eta]^beta untuk setiap sisi (pembilang Persamaan II-3).

    eta_beta = eta ** beta dihitung sekali di awal karena eta tidak berubah.
    """
    n = tau.shape[0]
    info = np.empty_like(tau)
    if alpha == 1.0:
        for i in range(n):
            for j in range(n):
                info[i, j] = tau[i, j] * eta_beta[i, j]
    else:
        for i in range(n):
            for j in range(n):
                info[i, j] = (tau[i, j] ** alpha) * eta_beta[i, j]
    return info


@njit(cache=True)
def bangun_tur(info: np.ndarray, kandidat: np.ndarray, awal: int) -> np.ndarray:
    """Satu semut membangun tur dengan aturan transisi Persamaan (II-3).

    Pemilihan dilakukan dengan roulette wheel di antara daftar kandidat yang
    belum dikunjungi. Jika semua kandidat sudah dikunjungi, dipilih titik
    dengan nilai info terbesar di antara seluruh titik yang belum dikunjungi
    (Stützle and Hoos, 2000).
    """
    n = info.shape[0]
    k = kandidat.shape[1]
    dikunjungi = np.zeros(n, dtype=np.bool_)
    tur = np.empty(n, dtype=np.int64)
    bobot = np.empty(k, dtype=np.float64)
    tur[0] = awal
    dikunjungi[awal] = True
    for s in range(1, n):
        cur = tur[s - 1]
        total = 0.0
        for h in range(k):
            c = kandidat[cur, h]
            if dikunjungi[c]:
                bobot[h] = 0.0
            else:
                bobot[h] = info[cur, c]
                total += bobot[h]
        berikut = -1
        if total > 0.0:
            r = np.random.random() * total
            kum = 0.0
            for h in range(k):
                kum += bobot[h]
                if bobot[h] > 0.0 and kum >= r:
                    berikut = kandidat[cur, h]
                    break
            if berikut == -1:  # pengaman pembulatan floating point
                for h in range(k - 1, -1, -1):
                    if bobot[h] > 0.0:
                        berikut = kandidat[cur, h]
                        break
        else:
            terbaik = -1.0
            for j in range(n):
                if not dikunjungi[j] and info[cur, j] > terbaik:
                    terbaik = info[cur, j]
                    berikut = j
        tur[s] = berikut
        dikunjungi[berikut] = True
    return tur


@njit(cache=True)
def _balik(tur: np.ndarray, pos: np.ndarray, i: int, j: int) -> None:
    """Membalik segmen tur dari posisi i sampai j (melingkar, arah maju).

    Jika segmen lebih panjang dari separuh tur, yang dibalik adalah segmen
    komplemennya. Hasilnya tur yang sama dengan arah berlawanan, sehingga
    tetap setara pada TSP simetris namun lebih cepat.
    """
    n = tur.shape[0]
    panjang = (j - i) % n + 1
    if panjang * 2 > n:
        i, j = (j + 1) % n, (i - 1) % n
        panjang = n - panjang
    for _ in range(panjang // 2):
        a = tur[i]
        b = tur[j]
        tur[i] = b
        pos[b] = i
        tur[j] = a
        pos[a] = j
        i = (i + 1) % n
        j = (j - 1) % n


@njit(cache=True)
def dua_opt(tur: np.ndarray, jarak: np.ndarray, kandidat: np.ndarray) -> int:
    """Pencarian lokal 2-Opt (Algoritma II-2) dengan daftar kandidat dan
    don't-look bits (Johnson and McGeoch, 1997).

    Tur diubah langsung (in-place). Mengembalikan jumlah langkah perbaikan.
    Setiap langkah yang diterima memiliki gain > 0 sesuai Persamaan (II-11),
    sehingga panjang tur tidak pernah bertambah.
    """
    n = tur.shape[0]
    k = kandidat.shape[1]
    pos = np.empty(n, dtype=np.int64)
    for i in range(n):
        pos[tur[i]] = i
    dlb = np.zeros(n, dtype=np.bool_)
    urutan = np.random.permutation(n)
    jumlah_langkah = 0
    ada_perbaikan = True
    while ada_perbaikan:
        ada_perbaikan = False
        for idx in range(n):
            a = urutan[idx]
            if dlb[a]:
                continue
            membaik = False
            # Kasus 1: sisi (a, succ_a) dan (c, succ_c)
            pa = pos[a]
            succ_a = tur[(pa + 1) % n]
            d_a_succ = jarak[a, succ_a]
            for h in range(k):
                c = kandidat[a, h]
                g1 = d_a_succ - jarak[a, c]
                if g1 <= 0:
                    break
                succ_c = tur[(pos[c] + 1) % n]
                if succ_c == a:
                    continue
                gain = g1 + jarak[c, succ_c] - jarak[succ_a, succ_c]
                if gain > 0:
                    _balik(tur, pos, pos[succ_a], pos[c])
                    dlb[a] = False
                    dlb[succ_a] = False
                    dlb[c] = False
                    dlb[succ_c] = False
                    membaik = True
                    break
            if not membaik:
                # Kasus 2: sisi (pred_a, a) dan (pred_c, c)
                pa = pos[a]
                pred_a = tur[(pa - 1) % n]
                d_pred_a = jarak[pred_a, a]
                for h in range(k):
                    c = kandidat[a, h]
                    g1 = d_pred_a - jarak[a, c]
                    if g1 <= 0:
                        break
                    pred_c = tur[(pos[c] - 1) % n]
                    if pred_c == a:
                        continue
                    gain = g1 + jarak[pred_c, c] - jarak[pred_a, pred_c]
                    if gain > 0:
                        _balik(tur, pos, pos[a], pos[pred_c])
                        dlb[a] = False
                        dlb[pred_a] = False
                        dlb[c] = False
                        dlb[pred_c] = False
                        membaik = True
                        break
            if membaik:
                jumlah_langkah += 1
                ada_perbaikan = True
            else:
                dlb[a] = True
    return jumlah_langkah


@njit(cache=True)
def perbarui_feromon(
    tau: np.ndarray,
    tur_terbaik: np.ndarray,
    panjang_terbaik: float,
    rho: float,
    tau_min: float,
    tau_max: float,
) -> None:
    """Pembaruan feromon MMAS (Persamaan II-7 dan II-8) lalu pembatasan
    ke rentang [tau_min, tau_max].

    rho adalah persistensi feromon, sehingga 1 - rho adalah laju penguapan.
    """
    n = tau.shape[0]
    for i in range(n):
        for j in range(n):
            tau[i, j] *= rho
    delta = 1.0 / panjang_terbaik
    for s in range(n):
        a = tur_terbaik[s]
        b = tur_terbaik[(s + 1) % n]
        tau[a, b] += delta
        tau[b, a] += delta
    for i in range(n):
        for j in range(n):
            if tau[i, j] < tau_min:
                tau[i, j] = tau_min
            elif tau[i, j] > tau_max:
                tau[i, j] = tau_max


@njit(cache=True)
def satu_iterasi(
    info: np.ndarray,
    kandidat: np.ndarray,
    jarak: np.ndarray,
    m: int,
    pakai_2opt: bool,
) -> tuple:
    """m semut membangun tur, lalu masing-masing diperbaiki dengan 2-Opt.

    Mengembalikan (tur terbaik iterasi, panjangnya, rata-rata panjang).
    """
    n = info.shape[0]
    tur_ib = np.empty(n, dtype=np.int64)
    panjang_ib = np.int64(np.iinfo(np.int64).max)
    total = 0.0
    for _ in range(m):
        awal = np.random.randint(0, n)
        tur = bangun_tur(info, kandidat, awal)
        if pakai_2opt:
            dua_opt(tur, jarak, kandidat)
        L = panjang_tur(tur, jarak)
        total += L
        if L < panjang_ib:
            panjang_ib = L
            tur_ib[:] = tur
    return tur_ib, panjang_ib, total / m
