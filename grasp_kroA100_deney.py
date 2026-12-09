# -*- coding: utf-8 -*-
"""
GRASP ve Reaktif GRASP ile Gezgin Satıcı Problemi (kroA100)
Karamanoğlu Mehmetbey Üniversitesi - Veri Bilimi ve Analitiği Bölümü
Python Programlama Dönem Projesi

Açıklama:
    Bu betik, TSPLIB kütüphanesindeki 100 şehirli kroA100 problemi için
    herhangi bir hazır metasezgisel paketi kullanmadan saf Python ile
    GRASP ve Reaktif GRASP (Prais & Ribeiro, 2000) algoritmalarını uygular.
    Rapordaki tüm tabloları ve 4 adet 300 DPI grafiği birebir üretir.

Gereksinimler:
    Proje ana klasöründe data/kroA100.tsp ve data/kroA100.opt.tour dosyaları
    bulunmalıdır. Çalıştırıldığında grafikler/ klasörü otomatik oluşturulur.
"""

# =============================================================================
# 0. KÜTÜPHANELER VE ÇALIŞMA DİZİNİ KORUMASI
# =============================================================================
import math
import random
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Kod hangi klasörden çalıştırılırsa çalıştırılsın (VS Code, terminal vb.)
# kendi bulunduğu klasörü temel alır; böylece "dosya bulunamadı" hatası oluşmaz.
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

print(
    f"Hazır! Python {sys.version.split()[0]} | "
    f"matplotlib {matplotlib.__version__} | pandas {pd.__version__}"
)


# =============================================================================
# 1. VERİ OKUMA VE MESAFE MATRİSİ (TSPLIB EUC_2D STANDARDI)
# =============================================================================
def read_tsp(file_path):
    """TSPLIB (.tsp) dosyasından şehirlerin (x, y) koordinatlarını okur."""
    lines = Path(file_path).read_text(encoding="utf-8").splitlines()
    coords = []
    in_coords = False
    for line in lines:
        line = line.strip()
        if line == "NODE_COORD_SECTION":
            in_coords = True
        elif line == "EOF":
            break
        elif in_coords and line:
            parts = line.split()
            coords.append((float(parts[1]), float(parts[2])))
    return coords


def read_tour(file_path):
    """TSPLIB (.opt.tour) dosyasından 1-tabanlı şehir sırasını 0-tabanlı listeye çevirir."""
    lines = Path(file_path).read_text(encoding="utf-8").splitlines()
    tour = []
    in_tour = False
    for line in lines:
        line = line.strip()
        if line == "TOUR_SECTION":
            in_tour = True
        elif in_tour:
            for token in line.split():
                city_id = int(token)
                if city_id == -1:
                    return tour
                tour.append(city_id - 1)
    return tour


def euc_2d_distance(city_a, city_b):
    """TSPLIB EUC_2D kuralına göre Öklid mesafesini en yakın tam sayıya yuvarlar."""
    return int(math.hypot(city_a[0] - city_b[0], city_a[1] - city_b[1]) + 0.5)


def build_distance_matrix(coords):
    """Tüm şehir çiftleri arasındaki n x n simetrik mesafe matrisini oluşturur."""
    n = len(coords)
    return [
        [euc_2d_distance(coords[i], coords[j]) for j in range(n)]
        for i in range(n)
    ]


def tour_length(tour, dist_matrix):
    """Kapalı bir turun (başlangıç şehrine dönüş dâhil) toplam uzunluğunu hesaplar."""
    total = 0
    n = len(tour)
    for i in range(n - 1):
        total += dist_matrix[tour[i]][tour[i + 1]]
    total += dist_matrix[tour[-1]][tour[0]]
    return total


# =============================================================================
# 2. YEREL ARAMA (2-OPT) VE KARŞILAŞTIRMA YÖNTEMLERİ (NN VE GA)
# =============================================================================
def two_opt(tour, dist_matrix):
    """
    2-opt yerel arama algoritması:
    Turdaki kesişen veya gereksiz uzun iki kenarı koparıp aradaki şehir
    dizisini ters çevirerek turu kısaltır. İyileşme kalmayana kadar sürer.
    """
    best = tour[:]
    n = len(best)
    improved = True

    while improved:
        improved = False
        for i in range(n - 1):
            a, b = best[i], best[i + 1]
            row_a, row_b, dab = dist_matrix[a], dist_matrix[b], dist_matrix[a][b]
            last_j = n - 2 if i == 0 else n - 1

            for j in range(i + 2, last_j + 1):
                c = best[j]
                d = best[0] if j + 1 == n else best[j + 1]

                # Yeni kenarlar (a-c ve b-d) mevcutlardan (a-b ve c-d) kısaysa çevir
                if row_a[c] + row_b[d] < dab + dist_matrix[c][d]:
                    best[i + 1 : j + 1] = best[i + 1 : j + 1][::-1]
                    b = best[i + 1]
                    row_b, dab = dist_matrix[b], row_a[b]
                    improved = True

    return best


def nearest_neighbor(dist_matrix, start=0):
    """En Yakın Komşu (Nearest Neighbor) açgözlü sezgisel algoritması."""
    n = len(dist_matrix)
    tour = [start]
    unvisited = set(range(n))
    unvisited.remove(start)

    while unvisited:
        last = tour[-1]
        row = dist_matrix[last]
        nearest_city = min(unvisited, key=row.__getitem__)
        tour.append(nearest_city)
        unvisited.remove(nearest_city)

    return tour


def random_tour(n, rng):
    """0..n-1 şehirlerinden rastgele geçerli bir permütasyon turu üretir."""
    tour = list(range(n))
    rng.shuffle(tour)
    return tour


def tournament_selection(population, lengths, k, rng):
    """Popülasyondan rastgele k birey seçip en kısa tura sahip olanı döndürür."""
    candidates = rng.sample(range(len(population)), k)
    winner_idx = min(candidates, key=lengths.__getitem__)
    return population[winner_idx]


def order_crossover(parent1, parent2, rng):
    """Permütasyon bozulmadan Sıralı Çaprazlama (Order Crossover - OX) uygular."""
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n

    segment = parent1[a : b + 1]
    child[a : b + 1] = segment
    in_child = set(segment)

    reading_order = list(range(b + 1, n)) + list(range(0, b + 1))
    remaining = [parent2[i] for i in reading_order if parent2[i] not in in_child]

    idx = 0
    for pos in reading_order:
        if child[pos] is None:
            child[pos] = remaining[idx]
            idx += 1
    return child


def inversion_mutation(tour, rng):
    """Tur içinde rastgele seçilen bir alt diziyi ters çevirerek mutasyon uygular."""
    i, j = sorted(rng.sample(range(len(tour)), 2))
    tour[i : j + 1] = tour[i : j + 1][::-1]


def run_genetic_algorithm(
    dist_matrix, pop_size=100, generations=400, pc=0.9, pm=0.5, k=5, elite=2, seed=1
):
    """Eşit süre karşılaştırması için derste işlenen Genetik Algoritma (GA)."""
    rng = random.Random(seed)
    n = len(dist_matrix)
    population = [random_tour(n, rng) for _ in range(pop_size)]

    t_start = time.perf_counter()
    for gen in range(generations + 1):
        lengths = [tour_length(ind, dist_matrix) for ind in population]
        order = sorted(range(pop_size), key=lengths.__getitem__)
        best_idx = order[0]

        if gen == generations:
            break

        # Elitizm: en iyi bireyleri doğrudan yeni nesle aktar
        next_population = [population[order[e]][:] for e in range(elite)]
        while len(next_population) < pop_size:
            p1 = tournament_selection(population, lengths, k, rng)
            p2 = tournament_selection(population, lengths, k, rng)
            child = order_crossover(p1, p2, rng) if rng.random() < pc else p1[:]
            if rng.random() < pm:
                inversion_mutation(child, rng)
            next_population.append(child)
        population = next_population

    elapsed = time.perf_counter() - t_start
    return population[best_idx], lengths[best_idx], elapsed


# =============================================================================
# 3. GRASP VE REAKTİF GRASP ALGORİTMALARI
# =============================================================================
def greedy_randomized_construction(dist_matrix, alpha, rng):
    """
    GRASP Aşama 1 — Kısıtlı Aday Listesi (RCL) ile Tur Kurulumu:
    - Eşik = c_min + alpha * (c_max - c_min)
    - alpha = 0 -> saf açgözlü (yalnızca en yakın şehir)
    - alpha = 1 -> tamamen rastgele seçim
    """
    n = len(dist_matrix)
    start = rng.randrange(n)
    tour = [start]
    unvisited = set(range(n))
    unvisited.remove(start)

    while unvisited:
        last = tour[-1]
        row = dist_matrix[last]
        c_min = min(row[c] for c in unvisited)
        c_max = max(row[c] for c in unvisited)
        threshold = c_min + alpha * (c_max - c_min)

        rcl = [c for c in unvisited if row[c] <= threshold + 1e-9]
        chosen = rng.choice(rcl)
        tour.append(chosen)
        unvisited.remove(chosen)

    return tour


def run_grasp_fixed(dist_matrix, max_iter=200, alpha=0.2, seed=1):
    """Sabit alpha parametreli standart çok başlangıçlı GRASP algoritması."""
    rng = random.Random(seed)
    best_tour = None
    best_len = float("inf")
    history = []

    t_start = time.perf_counter()
    for _ in range(max_iter):
        initial_tour = greedy_randomized_construction(dist_matrix, alpha, rng)
        improved_tour = two_opt(initial_tour, dist_matrix)
        cand_len = tour_length(improved_tour, dist_matrix)

        if cand_len < best_len:
            best_len = cand_len
            best_tour = improved_tour
        history.append(best_len)

    elapsed = time.perf_counter() - t_start
    return best_tour, best_len, history, elapsed


def run_reactive_grasp(
    dist_matrix,
    max_iter=200,
    alphas=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    block_size=25,
    delta=10.0,
    seed=1,
):
    """
    Reaktif GRASP (Prais & Ribeiro, 2000):
    Her block_size iterasyonda bir, aday alpha değerlerinin ürettiği ortalama
    tur kalitesine göre seçim olasılıklarını q_k = (f* / A_k)^delta ile günceller.
    """
    rng = random.Random(seed)
    m = len(alphas)
    probs = [1.0 / m] * m
    sums = [0.0] * m
    counts = [0] * m

    best_tour = None
    best_len = float("inf")
    history = []

    t_start = time.perf_counter()
    for iteration in range(1, max_iter + 1):
        # Olasılık dağılımına (rulet tekeri) göre alpha seçimi
        r = rng.random()
        cumulative = 0.0
        selected_idx = m - 1
        for k in range(m):
            cumulative += probs[k]
            if r <= cumulative:
                selected_idx = k
                break

        initial_tour = greedy_randomized_construction(
            dist_matrix, alphas[selected_idx], rng
        )
        improved_tour = two_opt(initial_tour, dist_matrix)
        cand_len = tour_length(improved_tour, dist_matrix)

        sums[selected_idx] += cand_len
        counts[selected_idx] += 1

        if cand_len < best_len:
            best_len = cand_len
            best_tour = improved_tour
        history.append(best_len)

        # Blok sonunda olasılıkların uyarlamalı olarak güncellenmesi
        if iteration % block_size == 0:
            q_scores = [
                (best_len / (sums[k] / counts[k])) ** delta if counts[k] > 0 else 1.0
                for k in range(m)
            ]
            q_total = sum(q_scores)
            if q_total > 0:
                probs = [q / q_total for q in q_scores]

    elapsed = time.perf_counter() - t_start
    return best_tour, best_len, history, elapsed, probs


# =============================================================================
# 4. GÖRSELLEŞTİRME FONKSİYONLARI (4 ZORUNLU 300 DPI GRAFİK)
# =============================================================================
def save_all_charts(
    cities,
    opt_length,
    best_tour,
    best_len,
    rgrasp_histories,
    df_param,
    alphas_fixed,
    df_methods,
    out_dir,
):
    """Rapordaki 4 grafiği birebir aynı tasarım ve açıklama kutularıyla kaydeder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_iter = len(rgrasp_histories[0])

    # --- Grafik 1: En İyi Tur Haritası ---
    best_gap = 100.0 * (best_len - opt_length) / opt_length
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    xs = [cities[c][0] for c in best_tour] + [cities[best_tour[0]][0]]
    ys = [cities[c][1] for c in best_tour] + [cities[best_tour[0]][1]]

    ax.plot(xs, ys, color="#1f4e79", linewidth=1.6, zorder=1, label="Reaktif GRASP En İyi Turu")
    ax.scatter([p[0] for p in cities], [p[1] for p in cities], color="#1a202c", s=26, zorder=2, label="Şehirler (n = 100)")
    ax.scatter(
        [cities[best_tour[0]][0]],
        [cities[best_tour[0]][1]],
        color="#c53030",
        s=75,
        marker="s",
        zorder=3,
        label="Başlangıç Şehri",
    )
    ax.set_title(
        f"kroA100 — Reaktif GRASP ile Bulunan En İyi Tur\n"
        f"Tur Uzunluğu: {best_len} | Optimumdan Sapma: %{best_gap:.2f} (Optimum: {opt_length})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("X Koordinatı")
    ax.set_ylabel("Y Koordinatı")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "grafik_1_en_iyi_tur.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Grafik 2: 10 Koşuluk Yakınsama Eğrisi ---
    hist_mat = np.array(rgrasp_histories)
    iters = np.arange(1, max_iter + 1)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.fill_between(
        iters,
        hist_mat.min(axis=0),
        hist_mat.max(axis=0),
        color="#3182ce",
        alpha=0.22,
        label="En İyi – En Kötü Aralığı (10 Koşu)",
    )
    ax.plot(iters, hist_mat.mean(axis=0), color="#1f4e79", linewidth=2.2, label="Ortalama Tur Uzunluğu (10 Koşu)")
    ax.plot(iters, hist_mat.min(axis=0), color="#2f855a", linewidth=1.3, linestyle=":", label="En İyi Koşu")
    ax.axhline(opt_length, color="#c53030", linestyle="--", linewidth=1.7, label=f"Kanıtlanmış Optimum ({opt_length})")
    ax.set_title("kroA100 — Reaktif GRASP Yakınsama Grafiği (10 Bağımsız Koşu)", fontsize=12, fontweight="bold")
    ax.set_xlabel("İterasyon Sayısı")
    ax.set_ylabel("Tur Uzunluğu")
    ax.set_xlim(1, max_iter)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "grafik_2_yakinsama.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Kutu grafikleri için ortak Medyan / Ortalama açıklama (legend) öğeleri
    box_legend_handles = [
        Line2D([0], [0], color="#1a202c", linewidth=1.8, label="Medyan"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="#c53030",
            markeredgecolor="#1a202c",
            markersize=6.5,
            label="Ortalama",
        ),
    ]

    # --- Grafik 3: Parametre Karşılaştırması (Kutu Grafiği) ---
    param_order = [f"α={a}" for a in alphas_fixed] + ["Reaktif GRASP"]
    param_groups = [df_param[df_param["setting"] == s]["gap"].tolist() for s in param_order]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bp = ax.boxplot(
        param_groups,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#c53030",
            "markeredgecolor": "#1a202c",
            "markersize": 5.5,
        },
        medianprops={"color": "#1a202c", "linewidth": 1.8},
    )
    for box, col in zip(bp["boxes"], ["#cbd5e0", "#90cdf4", "#63b3ed", "#90cdf4", "#cbd5e0", "#48bb78"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    for i, group in enumerate(param_groups, start=1):
        ax.text(i, max(group) + 0.08, f"Ort: %{np.mean(group):.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(1, len(param_order) + 1))
    ax.set_xticklabels(param_order)
    ax.set_title("GRASP Parametre Karşılaştırması: Sabit α Değerleri ve Reaktif GRASP (10 Koşu)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Algoritma Ayarı")
    ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.05, top=max(max(g) for g in param_groups) + 0.45)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=box_legend_handles, loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "grafik_3_parametre_karsilastirma.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Grafik 4: Yöntem Karşılaştırması (Kutu Grafiği) ---
    method_order = ["En Yakın Komşu", "En Yakın Komşu + 2-opt", "Genetik Algoritma", "Reaktif GRASP"]
    method_groups = [df_methods[df_methods["method"] == m]["gap"].tolist() for m in method_order]
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    bp = ax.boxplot(
        method_groups,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#c53030",
            "markeredgecolor": "#1a202c",
            "markersize": 6.0,
        },
        medianprops={"color": "#1a202c", "linewidth": 1.8},
    )
    for box, col in zip(bp["boxes"], ["#fbd38d", "#9ae6b4", "#b794f4", "#63b3ed"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    top_max = max(max(g) for g in method_groups)
    for i, group in enumerate(method_groups, start=1):
        ax.text(i, max(group) + top_max * 0.025, f"Ort: %{np.mean(group):.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(1, len(method_order) + 1))
    ax.set_xticklabels(method_order)
    ax.set_title("kroA100 Yöntem Karşılaştırması (10 Koşu — Optimumdan Sapma)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Yöntem")
    ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.5, top=top_max * 1.15)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=box_legend_handles, loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "grafik_4_yontem_karsilastirma.png", dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# 5. ANA ÇALIŞTIRMA AKIŞI (DOĞRULAMA + DENEYLER + TABLOLAR + GRAFİKLER)
# =============================================================================
def main():
    # 1) Veri yükleme ve optimum doğrulama (21282)
    tsp_path = BASE_DIR / "data" / "kroA100.tsp"
    opt_path = BASE_DIR / "data" / "kroA100.opt.tour"

    cities = read_tsp(tsp_path)
    n = len(cities)
    print(f"Şehir sayısı: {n} | İlk 3 şehir: {cities[:3]}")

    D = build_distance_matrix(cities)
    opt_tour = read_tour(opt_path)
    opt_length = tour_length(opt_tour, D)
    print(f"Doğrulama -> Optimal tur uzunluğu: {opt_length} (Beklenen: 21282)")
    assert opt_length == 21282, "Hata: Optimal tur uzunluğu 21282 çıkmalıdır!"

    # 2) Deney ayarları
    NUM_RUNS = 10
    MAX_ITER = 200
    ALPHAS_FIXED = [0.0, 0.1, 0.2, 0.3, 0.5]
    RGRASP_ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    # 3) Sabit alpha ve Reaktif GRASP deneyleri (10 bağımsız tohum)
    param_rows = []
    rgrasp_histories = []
    rgrasp_best_tour = None
    rgrasp_best_len = float("inf")

    for alpha in ALPHAS_FIXED:
        for seed in range(1, NUM_RUNS + 1):
            _, length, _, elapsed = run_grasp_fixed(D, max_iter=MAX_ITER, alpha=alpha, seed=seed)
            param_rows.append({
                "setting": f"α={alpha}",
                "seed": seed,
                "length": length,
                "gap": 100.0 * (length - opt_length) / opt_length,
                "time": elapsed,
            })

    for seed in range(1, NUM_RUNS + 1):
        tour, length, history, elapsed, _ = run_reactive_grasp(
            D, max_iter=MAX_ITER, alphas=RGRASP_ALPHAS, seed=seed
        )
        param_rows.append({
            "setting": "Reaktif GRASP",
            "seed": seed,
            "length": length,
            "gap": 100.0 * (length - opt_length) / opt_length,
            "time": elapsed,
        })
        rgrasp_histories.append(history)
        if length < rgrasp_best_len:
            rgrasp_best_len = length
            rgrasp_best_tour = tour

    df_param = pd.DataFrame(param_rows)
    print("\n=== PARAMETRE KARŞILAŞTIRMASI (TABLO 2) ===")
    print(
        df_param.groupby("setting", sort=False)
        .agg(
            en_iyi=("length", "min"),
            ortalama=("length", "mean"),
            std=("length", "std"),
            ort_sapma=("gap", "mean"),
            sure=("time", "mean"),
        )
        .round(2)
    )

    # 4) Yöntem karşılaştırması (NN, NN + 2-opt, GA, Reaktif GRASP)
    method_rows = []
    start_cities = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]

    for run_idx, start_city in enumerate(start_cities, start=1):
        t0 = time.perf_counter()
        len_nn = tour_length(nearest_neighbor(D, start=start_city), D)
        method_rows.append({
            "method": "En Yakın Komşu",
            "run": run_idx,
            "length": len_nn,
            "gap": 100.0 * (len_nn - opt_length) / opt_length,
            "time": time.perf_counter() - t0,
        })

        t0 = time.perf_counter()
        len_nn2 = tour_length(two_opt(nearest_neighbor(D, start=start_city), D), D)
        method_rows.append({
            "method": "En Yakın Komşu + 2-opt",
            "run": run_idx,
            "length": len_nn2,
            "gap": 100.0 * (len_nn2 - opt_length) / opt_length,
            "time": time.perf_counter() - t0,
        })

    for seed in range(1, NUM_RUNS + 1):
        _, len_ga, elapsed_ga = run_genetic_algorithm(
            D, pop_size=100, generations=400, seed=seed
        )
        method_rows.append({
            "method": "Genetik Algoritma",
            "run": seed,
            "length": len_ga,
            "gap": 100.0 * (len_ga - opt_length) / opt_length,
            "time": elapsed_ga,
        })

    for _, row in df_param[df_param["setting"] == "Reaktif GRASP"].iterrows():
        method_rows.append({
            "method": "Reaktif GRASP",
            "run": int(row["seed"]),
            "length": int(row["length"]),
            "gap": row["gap"],
            "time": row["time"],
        })

    df_methods = pd.DataFrame(method_rows)
    print("\n=== YÖNTEM KARŞILAŞTIRMASI (TABLO 3) ===")
    print(
        df_methods.groupby("method", sort=False)
        .agg(
            en_iyi=("length", "min"),
            ortalama=("length", "mean"),
            std=("length", "std"),
            ort_sapma=("gap", "mean"),
            sure=("time", "mean"),
        )
        .round(3)
    )

    # 5) 4 adet 300 DPI grafiği kaydet
    out_dir = BASE_DIR / "grafikler"
    save_all_charts(
        cities=cities,
        opt_length=opt_length,
        best_tour=rgrasp_best_tour,
        best_len=rgrasp_best_len,
        rgrasp_histories=rgrasp_histories,
        df_param=df_param,
        alphas_fixed=ALPHAS_FIXED,
        df_methods=df_methods,
        out_dir=out_dir,
    )
    print(f"\nTamamlandı! Grafikler {out_dir} klasörüne 300 DPI PNG olarak kaydedildi.")


if __name__ == "__main__":
    main()
