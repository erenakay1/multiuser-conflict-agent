# Yol Haritası (GP1)

| Hafta | Tarih | Eren | Yusuf | Hocaya giden |
|---|---|---|---|---|
| H1 | 2–8 Kas | Repo kurulumu, Muses-Bench'in çalıştırılması | MAP + 3–4 yeni makale | Haftalık rapor |
| H2 | 9–15 Kas | Problemin formal tanımı, Harness-MU kodunun incelenmesi | Senaryo şeması, çakışma türleri, etiketleme kılavuzu | 1. ara rapor (literatür + problem tanımı) |
| H3 | 16–22 Kas | Senaryo üreteci, kısıt çıkarıcı v0 | İlk 50 senaryonun etiketlenmesi | Haftalık rapor |
| H4 | 23–29 Kas | Simülasyon altyapısı, S0 | ~300 senaryo + etiketler, S1/S2 | Haftalık rapor |
| H5 | 30 Kas–6 Ara | Kural + zero-shot dedektör, P/R/F1 | Veri seti istatistikleri, hata analizi | 2. ara rapor |
| H6 | 7–13 Ara | DeBERTa fine-tune | S3 uzlaştırma | Haftalık rapor |
| H7 | 14–20 Ara | Uçtan uca pipeline, pilot, tam deney, metrikler, Wilcoxon, grafikler | S4 oylama/Borda; rapor: giriş, literatür, benzer uygulamalar | Haftalık rapor |
| H8 | 21–24 Ara | Rapor: yöntem, bulgular, tartışma; Turnitin yüklemesi ve düzeltmeler | Rapor: diyagram açıklamaları, biçimlendirme, kaynakça | **GP1 final raporu (Turnitin, 24 Ara 16:00)** |

**Takvim değişikliği (17 Ara 2026):** Hoca final raporunun son tarihini 24 Aralık 16:00 (Turnitin;
e-postada 25 Aralık) olarak duyurdu; geç teslim kabul edilmiyor ve benzerlik oranı (yapay zeka raporu
dahil) %20'nin altında olmalı. Eski plandaki H8 (tam deneyler, istatistik, grafikler) H7'ye çekildi,
H9–H10 (rapor yazımı, sunum) H8'e sıkıştırıldı. GP1'de sunum yok; jüri sunumu GP2'de.

**GP2'ye devredenler:** tespit + çıkarma hatalarıyla uçtan uca deney (tüm veri seti), kullanıcı
çalışması (RQ3), etiketleme kılavuzu v2, 250 üreteç etiketli senaryonun insan etiketlemesi.

**Kritik nokta:** H4 sonunda veri seti ve baseline'lar hazır olmalı.

Koddaki `# TODO(Hn)` işaretleri bu tablodaki haftalara karşılık gelir:
`grep -rn "TODO(H3)" src/`
