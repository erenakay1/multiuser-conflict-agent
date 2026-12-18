# GP1 Final Raporu — çalışma klasörü

**Son tarih:** Turnitin, 24 Aralık 2026 16:00 (geç teslim yok; tekrar yükleme açık). Benzerlik oranı,
yapay zeka raporu dahil, %20'nin altında olmalı. Son halini hoca onaylar.

## İçerik
| Dosya / klasör | Ne |
|---|---|
| `GP1_Final_Report_skeleton.docx` | Üniversite şablonunda (APPENDIX 2) iskelet: kapak, ön sayfalar, bölüm başlıkları, tablolar, şekiller, kaynakça. Metin yerleri sarı vurgulu "… YAZACAK" notlarıdır. |
| `figures/` | Sonuç grafikleri (`mucon analyze` çıktısı, 300 dpi). |
| `diagrams/` | UML diyagramları; kaynakları `.dot` (Graphviz) ve `sequence.py`. |
| `data/` | Tabloların kaynağı: `metrics.csv`, `wilcoxon.csv`, `by_kind.csv`, `by_group_size.csv`, `summary.json`, `extra_stats.json`. |
| `template/` | Üniversitenin özgün şablonu. |

## Nasıl kullanılır
1. `GP1_Final_Report_skeleton.docx` dosyasını **kopyalayıp** (ör. `GP1_Final_Report.docx`) kopyada yazın.
2. Word'de açılışta "alanları güncelle" sorusuna Evet deyin; içindekiler, tablo ve şekil listeleri
   oluşur. Sonradan güncellemek için listeye sağ tıklayıp "Alanı Güncelleştir".
3. Her sarı notu kendi cümlelerinizle yazdığınız metinle değiştirin ve notu silin. Notlar Türkçe ve
   olgusaldır; rapora girmez. Teslimden önce belgede "YAZACAK" aratın: hiç kalmamalı.
4. Yazım kuralları (APPENDIX 3): Times New Roman 12, 1,5 satır aralığı, iki yana yaslı; edilgen
   çatı; başlıktan hemen sonra tablo ya da şekil gelmez (önce en az bir cümle); her tablo ve şekle
   metinde atıf yapılır; kaynak gösterimi APA.
5. Kaynakçada metinde atıf yapılmayan kayıtları silin; doğrulanamayan üç kaydı tamamlayın.

## İş bölümü (notlardaki etiketler)
- **Eren:** 1.2 Purpose, 4.2, 4.4, 4.5, 4.6.1–4.6.3, 4.7, 4.9, 5.2–5.4, 6.1, 6.2, 6.3.3, 6.4, 7.1.
- **Yusuf:** 1 giriş, 1.1, 2, 3, 4.3, 4.6.4–4.6.5, 5.1, 5.5, 6.3.2, 6.3.4, 7.2.
- **Birlikte:** önsöz, özet, 1.3, 4.1, 4.8, 6.3, 6.3.1, 6.3.5, 7.3, 8, kaynakça.

## Yeniden üretme
Sonuçlar değişirse iskelet yeniden üretilebilir; **yazmaya başladıktan sonra çalıştırmayın**
(çıktının üzerine yazar). Yalnızca tablo ve şekilleri güncellemek için yeni çıktıdan kopyalayın.

```bash
uv run python -m mucon analyze results/<tarih>_h8_strategies
uv run --with python-docx python scripts/build_report_skeleton.py \
    --template "docs/final-report/template/APPENDIX 2 - Graduation Project Writing Template.docx" \
    --results results/<tarih>_h8_strategies --detector-results results/<tarih>_h8_detectors
dot -Tpng -Gdpi=200 docs/final-report/diagrams/class.dot -o docs/final-report/diagrams/class.png
```

## Teslim öncesi kontrol listesi
- [ ] Sarı not kalmadı; beyan metni iki kişi için uyarlandı ve imzalandı.
- [ ] Özet 200–500 kelime, 3–5 anahtar kelime; Türkçe özet ve başlık kontrol edildi.
- [ ] Bölüm 3'te en az 4 benzer uygulama, uygulama başına en fazla 2 görsel.
- [ ] Bölüm 4.1'de her araç için alt başlık ve logo.
- [ ] Bölüm 5'te her diyagramın açıklaması; ana senaryo ve en az 2 alt senaryo.
- [ ] Hiçbir tablo ya da şekil iki sayfaya bölünmüyor; tabloların önünde büyük boşluk kalmadı (metni kaydırın).
- [ ] İçindekiler, tablo ve şekil listeleri güncel; sayfa numaraları (ön sayfalar i, ii, …; giriş 1'den).
- [ ] Turnitin'e ilk yükleme (hedef: 21–22 Aralık), benzerlik oranı hocadan öğrenildi.
- [ ] Hoca onayı; son yükleme 24 Aralık 16:00'dan önce; benzerlik raporu "PLAGIARISM REPORT" sayfasına eklendi.
