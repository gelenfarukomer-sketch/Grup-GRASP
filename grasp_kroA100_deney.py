# GRASP ve Reaktif GRASP ile Gezgin Satıcı Problemi (kroA100)
# Rapordaki ve sunumdaki tüm tabloları ve 6 adet 300 DPI grafiği birebir üretir.

import math, random, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # VS Code/Windows'ta grafik penceresi hatasını önler
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Kodun bulunduğu klasörü otomatik bul (data/ veya aynı klasördeki dosyaları okur)
BASE_DIR = Path(__file__).resolve().parent

def dosya_bul(dosya_adi):
    for yol in (BASE_DIR / "data" / dosya_adi, BASE_DIR / dosya_adi):
        if yol.exists():
            return yol
    raise FileNotFoundError(f"'{dosya_adi}' bulunamadı! Dosyayı '{BASE_DIR / 'data'}' klasörüne koyun.")

print(f"Hazır! Python {sys.version.split()[0]} | matplotlib {matplotlib.__version__} | pandas {pd.__version__}", flush=True)

# =============================================================================
# 1. VERİ OKUMA, MESAFE MATRİSİ VE OPTİMUM DOĞRULAMA
# =============================================================================
def read_tsp(path):
    coords, in_coords = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "NODE_COORD_SECTION":
            in_coords = True
        elif line == "EOF":
            break
        elif in_coords and line:
            parts = line.split()
            coords.append((float(parts[1]), float(parts[2])))
    return coords

def read_tour(path):
    tour, in_tour = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "TOUR_SECTION":
            in_tour = True
        elif in_tour:
            for tok in line.split():
                val = int(tok)
                if val == -1:
                    return tour
                tour.append(val - 1)  # TSPLIB 1'den, Python 0'dan başlar
    return tour

def distance(a, b):
    # TSPLIB EUC_2D kuralı: Öklid mesafesini en yakın tam sayıya yuvarla
    return int(math.hypot(a[0] - b[0], a[1] - b[1]) + 0.5)

def tour_length(tour, D):
    # Son şehirden başlangıç şehrine dönüş + ardışık şehirler arası mesafe
    total = D[tour[-1]][tour[0]]
    for i in range(len(tour) - 1):
        total += D[tour[i]][tour[i + 1]]
    return total

cities = read_tsp(dosya_bul("kroA100.tsp"))
n = len(cities)
D = [[distance(cities[i], cities[j]) for j in range(n)] for i in range(n)]

opt_tour = read_tour(dosya_bul("kroA100.opt.tour"))
opt_length = tour_length(opt_tour, D)
print(f"Şehir sayısı: {n} | Doğrulanan optimal tur uzunluğu: {opt_length} (Beklenen: 21282)", flush=True)
assert opt_length == 21282, "Optimum tur uzunluğu 21282 olmalıdır!"

# =============================================================================
# 2. TABAN YÖNTEMLER (EN YAKIN KOMŞU, 2-OPT, GENETİK ALGORİTMA)
# =============================================================================
def random_tour(n, rng):
    tour = list(range(n))
    rng.shuffle(tour)
    return tour

def nearest_neighbor(D, start=0):
    tour = [start]
    unvisited = set(range(len(D))) - {start}
    while unvisited:
        row = D[tour[-1]]
        nxt = min(unvisited, key=row.__getitem__)
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour

def two_opt(tour, D):
    # Tur sonuna başlangıç şehrini ekleyerek (t) döngüsel kenar kontrolünü basitleştir
    t = tour + [tour[0]]
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]
            row_a, row_b = D[a], D[b]
            ab = row_a[b]
            last_j = n - 2 if i == 0 else n - 1
            for j in range(i + 2, last_j + 1):
                c, d = t[j], t[j + 1]
                # (a,b) ve (c,d) kenarlarını koparıp (a,c) ve (b,d) bağlamak daha kısaysa ters çevir
                if row_a[c] + row_b[d] < ab + D[c][d]:
                    t[i + 1 : j + 1] = t[i + 1 : j + 1][::-1]
                    if j == n - 1:
                        t[n] = t[0]
                    b = t[i + 1]
                    row_b = D[b]
                    ab = row_a[b]
                    improved = True
    return t[:n]

def tournament(population, lengths, k, rng):
    candidates = rng.sample(range(len(population)), k)
    winner = min(candidates, key=lengths.__getitem__)
    return population[winner]

def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    in_child = set(child[a : b + 1])
    order = list(range(b + 1, n)) + list(range(0, b + 1))
    remaining = [p2[i] for i in order if p2[i] not in in_child]
    pos = 0
    for i in order:
        if child[i] is None:
            child[i] = remaining[pos]
            pos += 1
    return child

def inversion_mutation(tour, rng):
    i, j = sorted(rng.sample(range(len(tour)), 2))
    tour[i : j + 1] = tour[i : j + 1][::-1]

def ga_run(D, pop_size=100, generations=400, pc=0.9, pm=0.5, k=5, elite=2, seed=1):
    rng = random.Random(seed)
    population = [random_tour(len(D), rng) for _ in range(pop_size)]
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
                inversion_mutation(child, rng)
            new_pop.append(child)
        population = new_pop
    return population[best_idx], lengths[best_idx], time.perf_counter() - t0

# =============================================================================
# 3. GRASP VE REAKTİF GRASP ÇEKİRDEĞİ
# =============================================================================
def greedy_randomized_construction(D, alpha, rng):
    start = rng.randrange(len(D))
    tour = [start]
    unvisited = set(range(len(D))) - {start}
    while unvisited:
        row = D[tour[-1]]
        dists = [row[c] for c in unvisited]
        c_min, c_max = min(dists), max(dists)
        # Kısıtlı Aday Listesi (RCL) eşik değeri: alpha=0 tam açgözlü, alpha=1 tam rastgele
        threshold = c_min + alpha * (c_max - c_min) + 1e-9
        rcl = [c for c in unvisited if row[c] <= threshold]
        chosen = rng.choice(rcl)
        tour.append(chosen)
        unvisited.remove(chosen)
    return tour

def grasp_fixed(D, max_iter=200, alpha=0.2, seed=1):
    rng = random.Random(seed)
    best_tour, best_len, history = None, float("inf"), []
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
    probs = [1.0 / m] * m          # Başlangıçta tüm alpha adayları eşit olasılıklı (1/6)
    sums, counts = [0.0] * m, [0] * m
    best_tour, best_len, history = None, float("inf"), []
    t0 = time.perf_counter()

    for it in range(1, max_iter + 1):
        # Rulet tekerleği seçimi ile olasılıklara göre bir alpha seç
        r, cum, idx = rng.random(), 0.0, m - 1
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

        # Her 25 iterasyonda bir (block_size) alpha olasılıklarını başarıya göre güncelle
        if it % block_size == 0:
            q = [(best_len / (sums[k] / counts[k])) ** delta if counts[k] > 0 else 1.0 for k in range(m)]
            q_sum = sum(q)
            if q_sum > 0:
                probs = [qk / q_sum for qk in q]

    return best_tour, best_len, history, time.perf_counter() - t0, probs

# =============================================================================
# 4. DENEYLERİN ÇALIŞTIRILMASI VE 6 GRAFİĞİN ÜRETİLMESİ
# =============================================================================
if __name__ == "__main__":
    t_genel = time.perf_counter()
    NUM_RUNS, MAX_ITER, BLOCK_SIZE = 10, 200, 25
    ALPHAS_FIXED = [0.0, 0.1, 0.2, 0.3, 0.5]
    RGRASP_ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    param_rows, rgrasp_histories, rgrasp_final_probs = [], [], []
    rgrasp_best_tour, rgrasp_best_len = None, float("inf")

    print("[1/4] Sabit alpha GRASP deneyleri çalışıyor...", flush=True)
    for alpha in ALPHAS_FIXED:
        for seed in range(1, NUM_RUNS + 1):
            _, length, _, elapsed = grasp_fixed(D, max_iter=MAX_ITER, alpha=alpha, seed=seed)
            gap = 100 * (length - opt_length) / opt_length
            param_rows.append({"setting": f"α={alpha}", "seed": seed, "length": length, "gap": gap, "time": elapsed})

    print("[2/4] Reaktif GRASP deneyleri çalışıyor...", flush=True)
    for seed in range(1, NUM_RUNS + 1):
        tour, length, hist, elapsed, probs = reactive_grasp(
            D, max_iter=MAX_ITER, alphas=RGRASP_ALPHAS, block_size=BLOCK_SIZE, seed=seed
        )
        gap = 100 * (length - opt_length) / opt_length
        param_rows.append({"setting": "Reaktif GRASP", "seed": seed, "length": length, "gap": gap, "time": elapsed})
        rgrasp_histories.append(hist)
        rgrasp_final_probs.append(probs)
        if length < rgrasp_best_len:
            rgrasp_best_len, rgrasp_best_tour = length, tour

    df_param = pd.DataFrame(param_rows)
    print("\n=== PARAMETRE KARŞILAŞTIRMASI ===", flush=True)
    print(df_param.groupby("setting", sort=False).agg(
        en_iyi=("length", "min"), ortalama=("length", "mean"), std=("length", "std"),
        ort_sapma=("gap", "mean"), sure=("time", "mean")
    ).round(2), flush=True)

    print("\n[3/4] Taban yöntemler ve Genetik Algoritma çalışıyor...", flush=True)
    method_rows = []
    for run_id, sc in enumerate([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], start=1):
        t0 = time.perf_counter()
        l_nn = tour_length(nearest_neighbor(D, start=sc), D)
        method_rows.append({"method": "En Yakın Komşu", "run": run_id, "length": l_nn,
                            "gap": 100 * (l_nn - opt_length) / opt_length, "time": time.perf_counter() - t0})
        t0 = time.perf_counter()
        l_nn2 = tour_length(two_opt(nearest_neighbor(D, start=sc), D), D)
        method_rows.append({"method": "En Yakın Komşu + 2-opt", "run": run_id, "length": l_nn2,
                            "gap": 100 * (l_nn2 - opt_length) / opt_length, "time": time.perf_counter() - t0})

    for seed in range(1, NUM_RUNS + 1):
        _, l_ga, el_ga = ga_run(D, pop_size=100, generations=400, seed=seed)
        method_rows.append({"method": "Genetik Algoritma", "run": seed, "length": l_ga,
                            "gap": 100 * (l_ga - opt_length) / opt_length, "time": el_ga})

    for _, row in df_param[df_param["setting"] == "Reaktif GRASP"].iterrows():
        method_rows.append({"method": "Reaktif GRASP", "run": int(row["seed"]), "length": int(row["length"]),
                            "gap": row["gap"], "time": row["time"]})

    df_methods = pd.DataFrame(method_rows)
    print("\n=== YÖNTEM KARŞILAŞTIRMASI ===", flush=True)
    print(df_methods.groupby("method", sort=False).agg(
        en_iyi=("length", "min"), ortalama=("length", "mean"), std=("length", "std"),
        ort_sapma=("gap", "mean"), sure=("time", "mean")
    ).round(3), flush=True)

    print("\n[4/4] 6 adet 300 DPI grafik kaydediliyor...", flush=True)
    out_dir = BASE_DIR / "grafikler"
    out_dir.mkdir(exist_ok=True)
    legend_handles = [
        Line2D([0], [0], color="#1a202c", linewidth=1.8, label="Medyan"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#c53030", markeredgecolor="#1a202c", markersize=6.5, label="Ortalama"),
    ]

    # --- GRAFİK 1: Reaktif GRASP ile Bulunan En İyi Tur ---
    best_gap = 100 * (rgrasp_best_len - opt_length) / opt_length
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    xs = [cities[c][0] for c in rgrasp_best_tour] + [cities[rgrasp_best_tour[0]][0]]
    ys = [cities[c][1] for c in rgrasp_best_tour] + [cities[rgrasp_best_tour[0]][1]]
    ax.plot(xs, ys, color="#1f4e79", linewidth=1.6, zorder=1, label="Reaktif GRASP En İyi Turu")
    ax.scatter([p[0] for p in cities], [p[1] for p in cities], color="#1a202c", s=26, zorder=2, label="Şehirler (n = 100)")
    ax.scatter([cities[rgrasp_best_tour[0]][0]], [cities[rgrasp_best_tour[0]][1]], color="#c53030", s=75, marker="s", zorder=3, label="Başlangıç Şehri")
    ax.set_title(f"kroA100 — Reaktif GRASP ile Bulunan En İyi Tur\nTur Uzunluğu: {rgrasp_best_len} | Optimumdan Sapma: %{best_gap:.2f} (Optimum: {opt_length})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X Koordinatı"); ax.set_ylabel("Y Koordinatı")
    ax.set_aspect("equal", adjustable="box"); ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_1_en_iyi_tur.png", dpi=300, bbox_inches="tight"); plt.close()

    # --- GRAFİK 2: Yakınsama Grafiği (10 Bağımsız Koşu) ---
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

    # --- GRAFİK 3: Parametre Karşılaştırması (Kutu Grafiği) ---
    param_order = [f"α={a}" for a in ALPHAS_FIXED] + ["Reaktif GRASP"]
    param_groups = [df_param[df_param["setting"] == s]["gap"].tolist() for s in param_order]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bp = ax.boxplot(param_groups, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "#c53030", "markeredgecolor": "#1a202c", "markersize": 5.5},
                    medianprops={"color": "#1a202c", "linewidth": 1.8})
    for box, col in zip(bp["boxes"], ["#cbd5e0", "#90cdf4", "#63b3ed", "#90cdf4", "#cbd5e0", "#48bb78"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    for i, g in enumerate(param_groups, start=1):
        ax.text(i, max(g) + 0.08, f"Ort: %{np.mean(g):.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(1, len(param_order) + 1)); ax.set_xticklabels(param_order)
    ax.set_title("GRASP Parametre Karşılaştırması: Sabit α Değerleri ve Reaktif GRASP (10 Koşu)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Algoritma Ayarı"); ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.05, top=max(max(g) for g in param_groups) + 0.45); ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_3_parametre_karsilastirma.png", dpi=300, bbox_inches="tight"); plt.close()

    # --- GRAFİK 4: Yöntem Karşılaştırması (Kutu Grafiği) ---
    method_order = ["En Yakın Komşu", "En Yakın Komşu + 2-opt", "Genetik Algoritma", "Reaktif GRASP"]
    method_groups = [df_methods[df_methods["method"] == m]["gap"].tolist() for m in method_order]
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    bp = ax.boxplot(method_groups, patch_artist=True, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "#c53030", "markeredgecolor": "#1a202c", "markersize": 6},
                    medianprops={"color": "#1a202c", "linewidth": 1.8})
    for box, col in zip(bp["boxes"], ["#fbd38d", "#9ae6b4", "#b794f4", "#63b3ed"]):
        box.set(facecolor=col, edgecolor="#2d3748", linewidth=1.3)
    top_max = max(max(g) for g in method_groups)
    for i, g in enumerate(method_groups, start=1):
        ax.text(i, max(g) + top_max * 0.025, f"Ort: %{np.mean(g):.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(1, len(method_order) + 1)); ax.set_xticklabels(method_order)
    ax.set_title("kroA100 Yöntem Karşılaştırması (10 Koşu — Optimumdan Sapma)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Yöntem"); ax.set_ylabel("Optimumdan Sapma (%)")
    ax.set_ylim(bottom=-0.5, top=top_max * 1.15); ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_4_yontem_karsilastirma.png", dpi=300, bbox_inches="tight"); plt.close()

    # --- GRAFİK 5: Reaktif GRASP — α Adaylarının Öğrenilen Seçilme Olasılıkları ---
    mean_final = np.mean(np.array(rgrasp_final_probs), axis=0) * 100
    init_prob = 100.0 / len(RGRASP_ALPHAS)
    x, width = np.arange(len(RGRASP_ALPHAS)), 0.36
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.bar(x - width / 2, [init_prob] * len(RGRASP_ALPHAS), width, label=f"Başlangıç Olasılığı (Eşit: %{init_prob:.2f})", color="#cbd5e0", edgecolor="#2d3748", linewidth=1.1, zorder=3)
    bar_colors = ["#1b365d" if v >= init_prob else "#5b9bd5" for v in mean_final]
    bars2 = ax.bar(x + width / 2, mean_final, width, label="200. İterasyon Sonu Öğrenilen Olasılık (10 Koşu Ort.)", color=bar_colors, edgecolor="#1a202c", linewidth=1.1, zorder=3)
    ax.axhline(init_prob, color="#c53030", linestyle="--", linewidth=1.4, zorder=4, label=f"Eşit Dağılım Referansı (1/6 = %{init_prob:.2f})")
    for bar, val in zip(bars2, mean_final):
        diff = val - init_prob
        ax.text(bar.get_x() + bar.get_width() / 2, max(val, init_prob) + 0.65, f"%{val:.1f}\n({diff:+.1f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e0", alpha=0.95, lw=0.7), zorder=5)
    ax.set_title("Reaktif GRASP — α Adaylarının Öğrenilen Seçilme Olasılıkları (10 Koşu Ort.)", fontsize=11.8, fontweight="bold", pad=12)
    ax.set_xlabel("Reaktif GRASP α Aday Kümesi"); ax.set_ylabel("Seçilme Olasılığı (%)")
    ax.set_xticks(x); ax.set_xticklabels([f"α = {a:.2f}" for a in RGRASP_ALPHAS]); ax.set_ylim(0, 24.8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.38, zorder=0); ax.legend(loc="upper right", frameon=True, fontsize=8.8)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_5_reaktif_olasiliklar.png", dpi=300, bbox_inches="tight"); plt.close()

    # --- GRAFİK 6: Yöntemlerin Ortalama Çalışma Süresi ve Çözüm Kalitesi Dengesi ---
    summary = df_methods.groupby("method", sort=False).agg(ort_sure=("time", "mean"), ort_sapma=("gap", "mean")).reset_index()
    g02 = df_param[df_param["setting"] == "α=0.2"]
    summary = pd.concat([summary.iloc[:3], pd.DataFrame([{"method": "GRASP (α=0.2)", "ort_sure": g02["time"].mean(), "ort_sapma": g02["gap"].mean()}]), summary.iloc[3:]], ignore_index=True)
    styles = [("#dd6b20", (20, -6)), ("#2f855a", (20, 6)), ("#805ad5", (-190, -18)), ("#3182ce", (-130, 56)), ("#0f5c6e", (-205, -8))]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.axhspan(-1.2, 3.2, color="#e6fffa", alpha=0.6, zorder=0, label="Yüksek Kalite Bölgesi (<%3 Sapma)")
    ax.axhline(0, color="#c53030", linestyle="--", linewidth=1.4, zorder=2, label="Kanıtlanmış Optimum (%0.00 Sapma)")
    for (_, row), (col, offset) in zip(summary.iterrows(), styles):
        ax.scatter(row["ort_sure"], row["ort_sapma"], s=210, color=col, edgecolor="#1a202c", linewidth=1.4, zorder=4)
        ax.annotate(f"{row['method']}\n(Sapma: %{row['ort_sapma']:.2f} | {row['ort_sure']:.3f} s)",
                    xy=(row["ort_sure"], row["ort_sapma"]), xytext=offset, textcoords="offset points", fontsize=8.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=col, alpha=0.95, lw=1.2),
                    arrowprops=dict(arrowstyle="->", color="#2d3748", lw=1.1, shrinkA=2, shrinkB=8), zorder=5)
    ax.set_title("kroA100 — Yöntemlerin Ortalama Çalışma Süresi ve Çözüm Kalitesi Dengesi", fontsize=11.8, fontweight="bold", pad=12)
    ax.set_xlabel("Ortalama Çalışma Süresi (saniye)"); ax.set_ylabel("Ortalama Optimumdan Sapma (%)")
    ax.set_xlim(-0.12, max(summary["ort_sure"].max() * 1.16, 1.62)); ax.set_ylim(-2.8, 32.5)
    ax.grid(True, linestyle="--", alpha=0.38, zorder=1); ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.54), frameon=True, fontsize=8.8)
    plt.tight_layout(); plt.savefig(out_dir / "grafik_6_sure_kalite_dengesi.png", dpi=300, bbox_inches="tight"); plt.close()

    print(f"\nTamamlandı! Toplam süre: {time.perf_counter() - t_genel:.2f} sn | 6 adet 300 DPI grafik '{out_dir}' klasörüne kaydedildi.", flush=True)
