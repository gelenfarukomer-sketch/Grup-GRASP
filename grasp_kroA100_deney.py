# GRASP ve Reaktif GRASP ile Gezgin Satıcı Problemi (kroA100)
# Bu betik, rapordaki tüm tabloları ve 4 adet 300 DPI grafiği birebir üretir.
# Kullanım: proje klasöründe data/kroA100.tsp ve data/kroA100.opt.tour bulunmalıdır.

# %% Aşama 0: ortam testi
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

print("Hazır! Python", sys.version.split()[0], "| matplotlib", matplotlib.__version__, "| pandas", pd.__version__)

# %% Aşama 1: veriyi oku (data/kroA100.tsp)
def read_tsp(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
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

cities = read_tsp("data/kroA100.tsp")
n = len(cities)
print(f"Şehir sayısı: {n} | İlk 3 şehir: {cities[:3]}")

# %% Aşama 2: mesafe matrisi (TSPLIB EUC_2D kuralı)
def distance(a, b):
    return int(math.hypot(a[0] - b[0], a[1] - b[1]) + 0.5)

D = [[distance(cities[i], cities[j]) for j in range(n)] for i in range(n)]

# %% Aşama 3: tur uzunluğu ve optimum doğrulama (tam 21282 olmalı)
def tour_length(tour, D):
    total = 0
    for i in range(len(tour) - 1):
        total += D[tour[i]][tour[i + 1]]
    total += D[tour[-1]][tour[0]]
    return total

def read_tour(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tour = []
    in_tour = False
    for line in lines:
        line = line.strip()
        if line == "TOUR_SECTION":
            in_tour = True
        elif in_tour:
            for tok in line.split():
                val = int(tok)
                if val == -1:
                    return tour
                tour.append(val - 1)
    return tour

opt_tour = read_tour("data/kroA100.opt.tour")
opt_length = tour_length(opt_tour, D)
print(f"Doğrulama -> Optimal tur uzunluğu: {opt_length} (Beklenen: 21282)")
assert opt_length == 21282

# %% Aşama 4: taban yöntemler (rastgele, en yakın komşu, 2-opt, GA)
def random_tour(n, rng):
    t = list(range(n))
    rng.shuffle(t)
    return t

def nearest_neighbor(D, start=0):
    n = len(D)
    tour = [start]
    unvisited = set(range(n))
    unvisited.remove(start)
    while unvisited:
        last = tour[-1]
        row = D[last]
        nxt = min(unvisited, key=row.__getitem__)
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour

def two_opt(tour, D):
    tour = tour[:]
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            row_a, row_b, dab = D[a], D[b], D[a][b]
            last_j = n - 2 if i == 0 else n - 1
            for j in range(i + 2, last_j + 1):
                c = tour[j]
                d = tour[0] if j + 1 == n else tour[j + 1]
                if row_a[c] + row_b[d] < dab + D[c][d]:
                    tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                    b = tour[i + 1]
                    row_b, dab = D[b], row_a[b]
                    improved = True
    return tour

def tournament(population, lengths, k, rng):
    candidates = rng.sample(range(len(population)), k)
    winner = min(candidates, key=lengths.__getitem__)
    return population[winner]

def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    seg = p1[a : b + 1]
    child[a : b + 1] = seg
    in_child = set(seg)
    reading_order = list(range(b + 1, n)) + list(range(0, b + 1))
    remaining = [p2[i] for i in reading_order if p2[i] not in in_child]
    k = 0
    for i in reading_order:
        if child[i] is None:
            child[i] = remaining[k]
            k += 1
    return child

def inversion(tour, rng):
    i, j = sorted(rng.sample(range(len(tour)), 2))
    tour[i : j + 1] = tour[i : j + 1][::-1]

def ga_run(D, pop_size=100, generations=400, pc=0.9, pm=0.5, k=5, elite=2, seed=1):
    rng = random.Random(seed)
    n = len(D)
    population = [random_tour(n, rng) for _ in range(pop_size)]
    t0 = time.perf_counter()
    for gen in range(generations + 1):
        lengths = [tour_length(t, D) for t in population]
        order = sorted(range(pop_size), key=lengths.__getitem__)
        best_idx = order[0]
        if gen == generations:
            break
        new_pop = [population[order[e]][:] for e in range(elite)]
        while len(new_pop) < pop_size:
            p1 = tournament(population, lengths, k, rng)
            p2 = tournament(population, lengths, k, rng)
            child = order_crossover(p1, p2, rng) if rng.random() < pc else p1[:]
            if rng.random() < pm:
                inversion(child, rng)
            new_pop.append(child)
        population = new_pop
    elapsed = time.perf_counter() - t0
    return population[best_idx], lengths[best_idx], elapsed

# %% Aşama 5: GRASP ve Reaktif GRASP çekirdeği
def greedy_randomized_construction(D, alpha, rng):
    n = len(D)
    start = rng.randrange(n)
    tour = [start]
    unvisited = set(range(n))
    unvisited.remove(start)
    while unvisited:
        last = tour[-1]
        row = D[last]
        c_min = min(row[c] for c in unvisited)
        c_max = max(row[c] for c in unvisited)
        threshold = c_min + alpha * (c_max - c_min)
        rcl = [c for c in unvisited if row[c] <= threshold + 1e-9]
        chosen = rng.choice(rcl)
        tour.append(chosen)
        unvisited.remove(chosen)
    return tour

def grasp_fixed(D, max_iter=200, alpha=0.2, seed=1):
    rng = random.Random(seed)
    best_tour, best_len = None, float("inf")
    history = []
    t0 = time.perf_counter()
    for _ in range(max_iter):
        cand = two_opt(greedy_randomized_construction(D, alpha, rng), D)
        clen = tour_length(cand, D)
        if clen < best_len:
            best_len, best_tour = clen, cand
        history.append(best_len)
    return best_tour, best_len, history, time.perf_counter() - t0

def reactive_grasp(D, max_iter=200, alphas=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30), block_size=25, delta=10.0, seed=1):
    rng = random.Random(seed)
    m = len(alphas)
    probs = [1.0 / m] * m
    sums, counts = [0.0] * m, [0] * m
    best_tour, best_len = None, float("inf")
    history = []
    t0 = time.perf_counter()
    for it in range(1, max_iter + 1):
        r = rng.random()
        cum, idx = 0.0, m - 1
        for k in range(m):
            cum += probs[k]
            if r <= cum:
                idx = k
                break
        cand = two_opt(greedy_randomized_construction(D, alphas[idx], rng), D)
        clen = tour_length(cand, D)
        sums[idx] += clen
        counts[idx] += 1
        if clen < best_len:
            best_len, best_tour = clen, cand
        history.append(best_len)
        if it % block_size == 0:
            q = [(best_len / (sums[k] / counts[k])) ** delta if counts[k] > 0 else 1.0 for k in range(m)]
            q_sum = sum(q)
            if q_sum > 0:
                probs = [qk / q_sum for qk in q]
    return best_tour, best_len, history, time.perf_counter() - t0, probs

# %% Aşama 6: Tüm deneyleri çalıştır ve 4 grafiği üret
if __name__ == "__main__":
    NUM_RUNS = 10
    MAX_ITER = 200
    ALPHAS_FIXED = [0.0, 0.1, 0.2, 0.3, 0.5]
    RGRASP_ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    param_rows = []
    rgrasp_histories = []
    rgrasp_best_tour, rgrasp_best_len = None, float("inf")

    for alpha in ALPHAS_FIXED:
        for seed in range(1, NUM_RUNS + 1):
            t, l, h, el = grasp_fixed(D, max_iter=MAX_ITER, alpha=alpha, seed=seed)
            param_rows.append({"setting": f"α={alpha}", "seed": seed, "length": l, "gap": 100*(l-opt_length)/opt_length, "time": el})

    for seed in range(1, NUM_RUNS + 1):
        t, l, h, el, _ = reactive_grasp(D, max_iter=MAX_ITER, alphas=RGRASP_ALPHAS, seed=seed)
        param_rows.append({"setting": "Reaktif GRASP", "seed": seed, "length": l, "gap": 100*(l-opt_length)/opt_length, "time": el})
        rgrasp_histories.append(h)
        if l < rgrasp_best_len:
            rgrasp_best_len, rgrasp_best_tour = l, t

    df_param = pd.DataFrame(param_rows)
    print("\n=== PARAMETRE KARŞILAŞTIRMASI ===")
    print(df_param.groupby("setting", sort=False).agg(en_iyi=("length","min"), ortalama=("length","mean"), std=("length","std"), ort_sapma=("gap","mean"), sure=("time","mean")).round(2))

    method_rows = []
    for idx, sc in enumerate([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], start=1):
        t0 = time.perf_counter()
        l_nn = tour_length(nearest_neighbor(D, start=sc), D)
        method_rows.append({"method": "En Yakın Komşu", "run": idx, "length": l_nn, "gap": 100*(l_nn-opt_length)/opt_length, "time": time.perf_counter()-t0})
        t0 = time.perf_counter()
        l_nn2 = tour_length(two_opt(nearest_neighbor(D, start=sc), D), D)
        method_rows.append({"method": "En Yakın Komşu + 2-opt", "run": idx, "length": l_nn2, "gap": 100*(l_nn2-opt_length)/opt_length, "time": time.perf_counter()-t0})

    for seed in range(1, NUM_RUNS + 1):
        _, l_ga, el_ga = ga_run(D, pop_size=100, generations=400, seed=seed)
        method_rows.append({"method": "Genetik Algoritma", "run": seed, "length": l_ga, "gap": 100*(l_ga-opt_length)/opt_length, "time": el_ga})

    for _, r in df_param[df_param["setting"] == "Reaktif GRASP"].iterrows():
        method_rows.append({"method": "Reaktif GRASP", "run": int(r["seed"]), "length": int(r["length"]), "gap": r["gap"], "time": r["time"]})

    df_methods = pd.DataFrame(method_rows)
    print("\n=== YÖNTEM KARŞILAŞTIRMASI ===")
    print(df_methods.groupby("method", sort=False).agg(en_iyi=("length","min"), ortalama=("length","mean"), std=("length","std"), ort_sapma=("gap","mean"), sure=("time","mean")).round(3))

    out_dir = Path("grafikler")
    out_dir.mkdir(exist_ok=True)

    # Grafik 1: En iyi tur
    rgrasp_best_gap = 100 * (rgrasp_best_len - opt_length) / opt_length
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    xs = [cities[c][0] for c in rgrasp_best_tour] + [cities[rgrasp_best_tour[0]][0]]
    ys = [cities[c][1] for c in rgrasp_best_tour] + [cities[rgrasp_best_tour[0]][1]]
    ax.plot(xs, ys, color="#1f4e79", linewidth=1.6, zorder=1, label="Reaktif GRASP En İyi Turu")
    ax.scatter([p[0] for p in cities], [p[1] for p in cities], color="#1a202c", s=26, zorder=2, label="Şehirler (n = 100)")
    ax.scatter([cities[rgrasp_best_tour[0]][0]], [cities[rgrasp_best_tour[0]][1]], color="#c53030", s=75, marker="s", zorder=3, label="Başlangıç Şehri")
    ax.set_title(f"kroA100 — Reaktif GRASP ile Bulunan En İyi Tur\nTur Uzunluğu: {rgrasp_best_len} | Optimumdan Sapma: %{rgrasp_best_gap:.2f} (Optimum: {opt_length})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X Koordinatı"); ax.set_ylabel("Y Koordinatı")
    ax.set_aspect("equal", adjustable="box"); ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_1_en_iyi_tur.png", dpi=300, bbox_inches="tight"); plt.close()

    # Grafik 2: Yakınsama
    hist_mat = np.array(rgrasp_histories)
    iters = np.arange(1, MAX_ITER + 1)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.fill_between(iters, hist_mat.min(axis=0), hist_mat.max(axis=0), color="#3182ce", alpha=0.22, label="En İyi – En Kötü Aralığı (10 Koşu)")
    ax.plot(iters, hist_mat.mean(axis=0), color="#1f4e79", linewidth=2.2, label="Ortalama Tur Uzunluğu (10 Koşu)")
    ax.plot(iters, hist_mat.min(axis=0), color="#2f855a", linewidth=1.3, linestyle=":", label="En İyi Koşu")
    ax.axhline(opt_length, color="#c53030", linestyle="--", linewidth=1.7, label=f"Kanıtlanmış Optimum ({opt_length})")
    ax.set_title("kroA100 — Reaktif GRASP Yakınsama Grafiği (10 Bağımsız Koşu)", fontsize=12, fontweight="bold")
    ax.set_xlabel("İterasyon Sayısı"); ax.set_ylabel("Tur Uzunluğu"); ax.set_xlim(1, MAX_ITER)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="upper right", frameon=True)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_2_yakinsama.png", dpi=300, bbox_inches="tight"); plt.close()

    # Grafik 3: Parametre karşılaştırması
    param_order = [f"α={a}" for a in ALPHAS_FIXED] + ["Reaktif GRASP"]
    param_groups = [df_param[df_param["setting"] == s]["gap"].tolist() for s in param_order]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bp = ax.boxplot(param_groups, patch_artist=True, showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#c53030", "markeredgecolor": "#1a202c", "markersize": 5.5}, medianprops={"color": "#1a202c", "linewidth": 1.8})
    for box, col in zip(bp["boxes"], ["#cbd5e0", "#90cdf4", "#63b3ed", "#90cdf4", "#cbd5e0", "#48bb78"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    for i, g in enumerate(param_groups, start=1):
        ax.text(i, max(g) + 0.08, f"Ort: %{np.mean(g):.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(1, len(param_order) + 1)); ax.set_xticklabels(param_order)
    ax.set_title("GRASP Parametre Karşılaştırması: Sabit α Değerleri ve Reaktif GRASP (10 Koşu)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Algoritma Ayarı"); ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.05, top=max(max(g) for g in param_groups) + 0.45); ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_3_parametre_karsilastirma.png", dpi=300, bbox_inches="tight"); plt.close()

    # Grafik 4: Yöntem karşılaştırması
    method_order = ["En Yakın Komşu", "En Yakın Komşu + 2-opt", "Genetik Algoritma", "Reaktif GRASP"]
    method_groups = [df_methods[df_methods["method"] == m]["gap"].tolist() for m in method_order]
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    bp = ax.boxplot(method_groups, patch_artist=True, showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#c53030", "markeredgecolor": "#1a202c", "markersize": 6}, medianprops={"color": "#1a202c", "linewidth": 1.8})
    for box, col in zip(bp["boxes"], ["#fbd38d", "#9ae6b4", "#b794f4", "#63b3ed"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    top_max = max(max(g) for g in method_groups)
    for i, g in enumerate(method_groups, start=1):
        ax.text(i, max(g) + top_max * 0.025, f"Ort: %{np.mean(g):.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(1, len(method_order) + 1)); ax.set_xticklabels(method_order)
    ax.set_title("kroA100 Yöntem Karşılaştırması (10 Koşu — Optimumdan Sapma)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Yöntem"); ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.5, top=top_max * 1.15); ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_4_yontem_karsilastirma.png", dpi=300, bbox_inches="tight"); plt.close()
    print("Grafikler grafikler/ klasörüne 300 DPI PNG olarak kaydedildi!")
