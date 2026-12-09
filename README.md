# GRASP ve Reaktif GRASP ile Gezgin Satıcı Problemi (`kroA100`)

Karamanoğlu Mehmetbey Üniversitesi — Veri Bilimi ve Analitiği Bölümü  
**Python Programlama Dönem Projesi (2026)**

## Grup Bilgileri

* **Grup Adı:** `[GRUP ADINIZI YAZINIZ]`
* **Algoritma:** GRASP (Açgözlü Rastgele Uyarlamalı Arama Prosedürü) ve Reaktif GRASP
* **Grup Üyeleri:**
  1. `[Öğrenci No 1]` — `[Üye 1 Ad Soyad]`
  2. `[Öğrenci No 2]` — `[Üye 2 Ad Soyad]`
  3. `[Öğrenci No 3]` — `[Üye 3 Ad Soyad]`

---

## Proje Hakkında

Bu projede TSPLIB kütüphanesindeki 100 şehirli **`kroA100`** Gezgin Satıcı Problemi (kanıtlanmış optimum: **21282**, `EUC_2D`) herhangi bir hazır metasezgisel kütüphanesi kullanılmadan, saf Python ile geliştirilen **GRASP** ve **Reaktif GRASP** (Prais & Ribeiro, 2000) algoritmalarıyla çözülmüştür.

* **Doğrulama:** `data/kroA100.opt.tour` optimal turu mesafe matrisi üzerinden ölçülerek tam **21282** değeri doğrulanmıştır.
* **Parametre Deneyi:** 5 sabit $\alpha \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ ve Reaktif GRASP ($A = \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30\}$, blok = 25, $\delta = 10$), her biri **10 bağımsız tohum** ve **200 iterasyon** ile test edilmiştir.
* **Yöntem Karşılaştırması:** En Yakın Komşu, En Yakın Komşu + 2-opt, Genetik Algoritma (eşit süre: 400 nesil, ~3.37 s), GRASP ($\alpha=0.2$) ve Reaktif GRASP karşılaştırılmıştır.

---

## Özet Sonuçlar (`kroA100`, Optimum = 21282)

| Yöntem | En İyi | Ortalama | Std. Sapma | Ort. Sapma (%) | Süre (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| En Yakın Komşu | 25943 | 27077.7 | 866.72 | %27.23 | 0.000 |
| En Yakın Komşu + 2-opt | 22026 | 22593.4 | 384.38 | %6.16 | 0.010 |
| Genetik Algoritma (400 nesil) | 25570 | 27097.4 | 1288.21 | %27.33 | 3.37 |
| **GRASP ($\alpha = 0.2$)** | **21393** | **21552.5** | **128.63** | **%1.27** | **3.20** |
| **Reaktif GRASP** | **21409** | **21629.1** | **133.24** | **%1.63** | **3.00** |

*(Not: Sabit $\alpha = 0.3$ deneyinde tekil en iyi çözüm **21305 — %0.11 sapma** olarak elde edilmiştir.)*

---

## Klasör Yapısı

```text
.
├── grasp_kroA100_deney.py            # Ana deney ve grafik üretim kodu
├── GRASP_kroA100_Proje_Raporu.docx   # Proje raporu (Word)
├── GRASP_kroA100_Sunum.pptx          # Proje sunumu (PowerPoint)
├── README.md                         # Proje açıklaması ve kullanım kılavuzu
├── data/
│   ├── kroA100.tsp                   # 100 şehirli TSPLIB veri dosyası
│   └── kroA100.opt.tour              # Kanıtlanmış optimal tur dosyası (21282)
├── grafikler/
│   ├── grafik_1_en_iyi_tur.png       # 300 DPI - En iyi bulunan tur
│   ├── grafik_2_yakinsama.png        # 300 DPI - 10 koşuluk yakınsama grafiği
│   ├── grafik_3_parametre_karsilastirma.png  # 300 DPI - α & Reaktif GRASP kutu grafiği
│   └── grafik_4_yontem_karsilastirma.png     # 300 DPI - Yöntem karşılaştırma grafiği
└── pdf/                              # Literatürde incelenen akademik makale PDF'leri
```

---

## Kurulum ve Çalıştırma

### 1. Gereksinimler

Python 3.10+ ve aşağıdaki temel kütüphaneler gereklidir:

```bash
pip install numpy pandas matplotlib
```

### 2. Kodu Çalıştırma

Proje ana klasöründe terminal açıp şu komutu çalıştırın:

```bash
python grasp_kroA100_deney.py
```

Kod çalıştırıldığında:
1. `data/kroA100.tsp` ve `data/kroA100.opt.tour` dosyalarını okuyup `21282` optimum değerini doğrular.
2. Tüm parametre ve yöntem karşılaştırma deneylerini 10'ar koşu hâlinde yürütüp özet tabloları konsola yazdırır.
3. 4 adet 300 DPI grafiği otomatik olarak `grafikler/` klasörüne kaydeder.
