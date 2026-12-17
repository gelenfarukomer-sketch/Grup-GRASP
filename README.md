# GRASP ve Reaktif GRASP ile Gezgin Satıcı Problemi (`kroA100`)

Karamanoğlu Mehmetbey Üniversitesi — Kamil Özdağ Fen Fakültesi  
Veri Bilimi ve Analitiği Bölümü  
**Python Programlama Dönem Projesi (2026)**

## Grup Bilgileri

* **Grup Adı:** GRASP
* **Algoritma:** GRASP (Açgözlü Rastgele Uyarlamalı Arama Prosedürü) ve Reaktif GRASP
* **Grup Üyeleri ve GitHub Depoları:**
  1. `251108029` — **Ömer Faruk Gelen** — [github.com/gelenfarukomer-sketch/Grup-GRASP](https://github.com/gelenfarukomer-sketch/Grup-GRASP)
  2. `251108005` — **Eren Alagöz** — [github.com/ealagoz233-cmd/Grup-GRASP](https://github.com/ealagoz233-cmd/Grup-GRASP)

---

## Proje Hakkında

Bu projede TSPLIB kütüphanesindeki 100 şehirli **`kroA100`** Gezgin Satıcı Problemi (kanıtlanmış optimum: **21282**, `EUC_2D`), herhangi bir hazır metasezgisel kütüphanesi kullanılmadan saf Python ile geliştirilen **GRASP** ve **Reaktif GRASP** (Prais & Ribeiro, 2000) algoritmalarıyla çözülmüştür.

* **Doğrulama:** `data/kroA100.opt.tour` optimal turu mesafe matrisi üzerinden ölçülerek tam **21282** değeri doğrulanmıştır (`berlin52` ön doğrulaması: **7542**).
* **Parametre Deneyi:** 5 sabit $\alpha \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ ayarı ve Reaktif GRASP ($A = \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$, blok = 25, $\delta = 10$), her biri **10 bağımsız tohum** ve **200 iterasyon** ile test edilmiştir.
* **Yöntem Karşılaştırması:** En Yakın Komşu, En Yakın Komşu + 2-opt, Genetik Algoritma (eşit süre: 400 nesil, 1.400 s), GRASP ($\alpha = 0.2$) ve Reaktif GRASP karşılaştırılmıştır.

---

## Özet Sonuçlar (`kroA100`, Optimum = 21282)

| Yöntem | En İyi | Ortalama | Std. Sapma | Ort. Sapma (%) | Süre (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| En Yakın Komşu | 25943 | 27077.7 | 866.72 | %27.23 | 0.001 |
| En Yakın Komşu + 2-opt | 22026 | 22593.4 | 384.38 | %6.16 | 0.006 |
| Genetik Algoritma (400 nesil) | 25570 | 27097.4 | 1288.21 | %27.33 | 1.400 |
| **GRASP ($\alpha = 0.2$)** | **21393** | **21552.5** | **128.63** | **%1.27** | **1.320** |
| **Reaktif GRASP** | **21409** | **21629.1** | **133.24** | **%1.63** | **1.253** |

*(Not: Sabit $\alpha = 0.3$ deneyinde tekil en iyi çözüm **21305 — %0.11 sapma** olarak elde edilmiştir.)*

---

## Klasör Yapısı

```text
.
├── grasp_kroA100_deney.py.py                  # Ana deney ve 6 grafik üretim kodu (~345 satır)
├── GRASP_kroA100_Proje_Raporu_Final.docx   # Proje raporu (Word)
├── GRASP_kroA100_Sunum_46_Slayt_Final.pptx         # Proje sunumu (PowerPoint)
├── README.md                               # Proje açıklaması ve kullanım kılavuzu
├── data/
│   ├── kroA100.tsp                         # 100 şehirli TSPLIB veri dosyası
│   └── kroA100.opt.tour                    # Kanıtlanmış optimal tur dosyası (21282)
├── grafikler/
│   ├── grafik_1_en_iyi_tur.png             # 300 DPI - Optimum vs. Reaktif GRASP en iyi turu
│   ├── grafik_2_yakinsama.png              # 300 DPI - 10 koşuluk yakınsama grafiği
│   ├── grafik_3_parametre_karsilastirma.png # 300 DPI - Sabit α ve Reaktif GRASP kutu grafiği
│   ├── grafik_4_yontem_karsilastirma.png   # 300 DPI - Yöntem karşılaştırma grafiği
│   ├── grafik_5_reaktif_olasiliklar.png    # 300 DPI - Reaktif GRASP α olasılık evrimi
│   └── grafik_6_sure_kalite_dengesi.png    # 300 DPI - Süre ve çözüm kalitesi dengesi
└── pdf/                                    # Literatürde incelenen akademik makale PDF'leri
```

---

## Kurulum ve Çalıştırma

### 1. Gereksinimler

Python 3.10+ ve aşağıdaki temel kütüphaneler gereklidir:

```bash
pip install numpy pandas matplotlib
```

### 2. Kodu Çalıştırma

Proje klasöründe terminal açıp şu komutu çalıştırın:

```bash
python grasp_kroA100_deney.py
```

Kod çalıştırıldığında:
1. `data/kroA100.tsp` ve `data/kroA100.opt.tour` dosyalarını otomatik bulup okuyarak `21282` optimum değerini doğrular.
2. Tüm parametre ve yöntem karşılaştırma deneylerini 10'ar koşu hâlinde yürütüp özet tabloları konsola yazdırır.
3. 6 adet 300 DPI grafiği otomatik olarak `grafikler/` klasörüne kaydeder.
