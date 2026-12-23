# Yazım notları — her sarı yere ne yazılacak

Bu dosya rapor metni **değildir**; her sarı notun yerine yazılacak paragrafın *içeriğini* madde madde
verir. Maddeler Türkçe ve olgusaldır (koddan ve sonuç dosyalarından). Cümleleri siz, İngilizce ve
edilgen çatıyla kurarsınız. Maddeleri sırayla çevirmek yerine 2–3 maddeyi tek cümlede birleştirin,
sırayı kendinize göre değiştirin; metin o zaman sizin olur.

Her alt bölüm için hedef: 1–2 paragraf (4–8 cümle). Tablo ya da şekil varsa metinde numarasıyla anın
("… are given in Table 4.2").

Kapsam: Eren'in ve ortak bölümlerin tamamı; Yusuf'un bölümlerinden koda ve sonuçlara dayananlar.
Bölüm 2, 3 ve 4.3 için kaynak `docs/literature/literature-table.md`, `docs/annotation-guideline.md`
ve H3–H5 haftalık raporlarıdır (kendi yazdığınız metinler).

---

## 1. INTRODUCTION

### 1 giriş (Yusuf)
- LLM ajanları artık tek kişiye değil, aynı sohbetteki birden çok kişiye hizmet ediyor (grup sohbeti, ortak planlama).
- Kişiler aynı ajana çelişen talimat verebilir; ajan bunu fark etmezse birinin isteğini sessizce çiğner.
- Bu proje: eşit yetkili kullanıcılarda çakışmanın tespiti ve çözüm stratejilerinin karşılaştırılması.
- Son paragraf: raporun bölümleri birer cümleyle (2 literatür, 3 benzer çalışmalar, 4 yöntem, 5 diyagramlar, 6 bulgular, 7 tartışma, 8 sonuç).

### 1.1 General Information (Yusuf)
- Çok kullanıcılı LLM ajanı nedir; tek kullanıcılı ajandan farkı (kimin talimatı, kimin tercihi).
- Talimat çakışması: iki talimatı birden sağlayan sonuç yok. Örnek: biri cuma, diğeri cumartesi.
- Literatür çakışmayı yetki sırasıyla çözüyor (Yang et al., 2026; Fan et al., 2026): rütbesi yüksek olan kazanır.
- Arkadaş grubu gibi eşit yetkili ortamlarda rütbe yok; bu durum için kural tanımlı değil → projenin çıkış noktası.

### 1.2 Purpose (Eren)
- Amaç: eşit yetkili kullanıcılarda (a) çakışma tespit yöntemlerini, (b) koordinasyon stratejilerini ölçülebilir biçimde karşılaştırmak.
- Çözüm yaklaşımı üç adım: mesajdan kısıt çıkarma → çakışma tespiti → strateji bir eylem seçer → plan üretilir.
- Sınama ortamı: grup etkinlik planlama (mekan, tarih, saat seçimi).

#### 1.2.1 Problem Definition (Eren)
Semboller `docs/problem-definition.md` ekindeki tabloda; aynısını kullanabilir ya da değiştirebilirsin.
- Kullanıcı kümesi U = {u₁ … uₙ}, n = 2–4; hepsinin yetkisi eşit.
- Oturum: sıralı mesaj dizisi M = (m₁ … m_T); her mesajın bir yazarı var.
- Kısıt: (kullanıcı, öznitelik, operatör, değer, sertlik). Öznitelikler 8 tane: tarih, saat, bütçe, konum, diyet, kapasite, erişilebilirlik, etkinlik türü. Operatörler: =, ≠, ≤, ≥, ∈, ∉. Sertlik: sert (vazgeçilmez) / yumuşak (tercih).
- Plan: (mekan, tarih, başlangıç saati); kişi başı fiyat mekandan gelir.
- Sağlama: plan kısıtın koşulunu karşılıyorsa p ⊨ c.
- Çakışma: iki kısıtı birlikte sağlayan hiçbir plan yoksa. Tanım ortama bağlıdır (mekan veritabanında öyle bir plan yok).
- Strateji: (oturum durumu, tespit edilen çakışmalar) → eylem. Eylemler: devam et, soru sor, uzlaşma öner, oylama aç, kısıt düşür.

#### 1.2.2 Research Questions (Eren)
- RQ1: çakışmalar otomatik olarak ne kadar doğru tespit edilir? (kesinlik, duyarlılık, F1)
- RQ2: stratejiler görev başarısı, adalet ve verimlilik açısından nasıl karşılaştırılır?
- RQ3 (kullanıcılar hangi stratejide kendini adil davranılmış hisseder) gerçek kullanıcı gerektirir → GP2.

### 1.3 Scope (birlikte)
- Tek alan: grup etkinlik planlama. Mekanlar gerçek değil, üretilmiş (mock) veritabanı.
- Kullanıcılar simüle (LLM); gerçek kullanıcı çalışması yok.
- Mesajlar İngilizce; grup 2–4 kişi; oturum başına tek etkinlik.
- Kapsam dışı: gizlilik/erişim denetimi, gerçek zamanlı arayüz, başka alanlar, gerçek kullanıcılar (GP2).

---

## 4. MATERIALS AND METHODS

### 4 giriş (Eren)
- Sistem altı parçadan oluşur: ortam, senaryo veri seti, kısıt çıkarıcı, dedektör, strateji, simüle kullanıcılar.
- Akış Şekil 5.3'te: mesaj gelir → kısıt çıkar → çakışma ara → strateji eylem seçer → sonunda plan.
- Bölümün devamı bu parçaları sırayla, sonunda metrikleri ve deney düzenini anlatır.

### 4.1 Tools and Technologies (birlikte)
- Giriş cümlesi + Tablo 4.1'e atıf. Her alt başlıkta 2 cümle yeter: araç nedir, projede ne için kullanıldı. Logo eklenecek.
- Python 3.14: tüm kod. uv: bağımlılık ve sanal ortam. pydantic: veri şemaları ve LLM çıktısının doğrulanması.
- Typer: komut satırı (`mucon run`, `mucon analyze`). openai kütüphanesi: Ollama ve DeepInfra aynı arayüzle çağrılır.
- Ollama + Llama 3.1 8B: geliştirmede yerel, ücretsiz. DeepInfra + Llama-3.3-70B: raporlanan deneyler.
- Transformers/PyTorch: DeBERTa eğitimi. scikit-learn: kappa ve sınıflandırma metrikleri. pandas: tablolar. SciPy: Wilcoxon. Matplotlib: grafikler. Graphviz: diyagramlar. pytest/Ruff: 204 test ve kod denetimi. Git/GitHub: branch + PR.

### 4.2 Event-Planning Environment (Eren)
- Ortam bellekte tutulan üretilmiş bir mekan veritabanı: 90 mekan, 9 etkinlik türü (her türden 10), sabit seed ile üretiliyor → tekrarlanabilir.
- Her mekanın: ilçesi (6 İstanbul ilçesi), kapasitesi, kişi başı fiyatı (TL), sunduğu diyet seçenekleri (4), müsait günleri, tekerlekli sandalye erişimi, etkinlik türü.
- Fiyat ve kapasite aralıkları türe göre (Tablo 4.2). Planlama penceresi 10 gün (4 Aralık 2026'dan başlar); saatler 10:00–23:00, saat başı.
- Sağduyu kuralları gömülü: steakhouse'ta vegan/vejetaryen yok; rooftop bar erişilebilir değil; fine dining en az 900 TL; escape room en fazla 8 kişi. Dolaylı çakışmalar bu kurallardan doğar.
- Plan = mekan + tarih + saat. Denetleyici bir planın tek bir kısıtı sağlayıp sağlamadığını kontrol eder; "uygun plan arama" tüm mekan × gün × saat birleşimlerini dener.
- Neden mock: çakışmanın var/yok olduğu kesin hesaplanabiliyor (altın etiket), sonuç dış servise bağlı değil.

### 4.3 Scenario Dataset (Yusuf)
- Kaynak: Tablo 4.3–4.5, `docs/annotation-guideline.md`, H3–H5 raporları.
- Senaryo = kişiler (gizli tercihleriyle) + sabit mesajlar + altın kısıtlar + altın çakışma etiketleri.
- Üretilen her etiket ortamda doğrulanıyor (çakışan çift için gerçekten plan yok, çakışmayan için var).
- 4.3.1: dört tür — direct (aynı öznitelik, bağdaşmaz değer), range (sayısal aralıklar kesişmiyor), indirect (farklı öznitelikler, sağduyu kuralı yüzünden), revision (aynı kişi kendi talebini değiştiriyor).
- 4.3.2: 50 senaryo, 462 mesaj çifti kör etiketlendi; uyum Tablo 4.5'te; 9 uyuşmazlık tartışılarak çözüldü.

### 4.4 Constraint Extraction (Eren)
- Girdi: tek bir kullanıcı mesajı. Çıktı: kısıt listesi (öznitelik, operatör, değer, sertlik).
- Zero-shot istem: izin verilen öznitelikler, operatörler, değer biçimleri (ISO tarih, SS:DD saat, TL bütçe), geçerli ilçe/diyet/etkinlik adları ve planlama penceresinin takvimi (gün adı = tarih) isteme yazılır.
- "X ya da Y" → ∈ operatörü ve liste; "X olmasın" → ≠; kişi önceki isteğini değiştiriyorsa yalnızca yenisi çıkarılır.
- Model JSON döndürür; çıktı pydantic şemasıyla doğrulanır. Geçersizse hata mesajı konuşmaya eklenip en fazla 2 kez yeniden denenir; yine olmazsa o mesaj kısıtsız sayılır ve hata sayacı artar.
- Değerlendirme: altın kısıtlarla mesaj düzeyinde eşleştirme; iki ölçü — yalnız öznitelik doğru mu, öznitelik + operatör + değer tam mı.

### 4.5 Conflict Detectors (Eren)
- Giriş: üç dedektör karşılaştırılıyor, oracle üst sınır (Tablo 4.6). İkisi kısıtlar üzerinde, ikisi doğrudan mesaj metni üzerinde çalışır.
- Oracle: çakışma tanımını doğrudan uygular — iki kısıtı birlikte sağlayan plan veritabanında var mı diye arar. Kısıtlar doğruysa hatasızdır; gerçek kullanımda mümkün değil (tüm veritabanını bilmek gerekir), bu yüzden yalnızca referans.
- Çakışma türü dört dedektörde de aynı kuralla atanır: aynı kişi → revision; farklı öznitelik → indirect; ≤/≥ varsa → range; kalan → direct.

#### 4.5.1 Rule-Based (Eren)
- Çıkarılmış kısıtları ikişer ikişer karşılaştırır; mekan veritabanına bakmaz, LLM çağırmaz.
- Aynı öznitelik, kategorik (tarih, saat, konum, etkinlik, erişim): her kısıtın izin verdiği değer kümesi hesaplanır; kümeler kesişmiyorsa çakışma.
- Aynı öznitelik, sayısal (bütçe, kapasite): kısıt bir aralığa çevrilir; aralıklar kesişmiyorsa çakışma (ör. en çok 300 TL × en az 800 TL).
- Diyet: biri X istiyor, diğeri X'i yasaklıyorsa çakışma.
- Farklı öznitelik (dolaylı): etkinlik türü ile diyet / erişim / bütçe / kapasite arasında sağduyu kuralları (vegan × steakhouse; 400 TL × fine dining; 10 kişi × escape room).
- Zayıf yanı: kısıt çıkarıcıya bağımlı; kurallar bu alana elle yazıldı.

#### 4.5.2 Zero-Shot LLM (Eren)
- Kısıt çıkarıcıya ihtiyaç duymaz; oturumdaki kullanıcı mesajlarını numaralı liste olarak tek istemde görür.
- İstemde: çakışma tanımı, dört türün birer örneği, çakışma *olmayan* örnekler (en çok 500 × en çok 800 gibi) ve takvim.
- Çıktı: çakışan mesaj numarası çiftleri + tür, JSON; şemayla doğrulanır. Geçersiz numara ve tekrar eden çift atılır.
- Model: Llama-3.3-70B, sıcaklık 0. Her yeni mesajda oturum baştan sorulur (oturum durumu başına 1 çağrı).

#### 4.5.3 Fine-Tuned DeBERTa (Eren)
- Mesaj çifti sınıflandırıcısı: (mesaj A, mesaj B) → çakışıyor / çakışmıyor. Konuşmacı adı metnin başına eklenir (revizyon aynı kişiden gelir).
- DeBERTa-v3-base, MNLI ile eğitilmiş modelden başlandı; çıkış katmanı 2 sınıfa indirildi.
- Veri: 300 senaryonun mesaj çiftleri; senaryo bazında %70/15/15 bölme (aynı senaryonun çiftleri tek kümede), senaryo türüne göre tabakalı. Eğitim: 3.734 satır, 204 pozitif (%5,5) → sınıf ağırlıklı kayıp.
- 3 epoch, batch 16, öğrenme oranı 2e-5, en fazla 128 token; Apple M5 üzerinde 11 dakika.
- Karar eşiği doğrulama kümesinde F1'i en yüksek yapan değer: 0,29.
- Karşılaştırma için aynı modelin eğitilmemiş (zero-shot NLI) hâli de denendi.

### 4.6 Coordination Strategies (birlikte)
- Giriş: strateji, oturum durumu ve tespit edilen çakışmaları alıp tek bir eylem döndürür; hepsi aynı arayüzü uygular → aynı ajanla değiştirilebilir (Tablo 4.7).
- Ortak kural: aynı kişinin iki talebi çakışıyorsa (revizyon) S1–S4'te yeni talep geçerlidir, soru sorulmaz.
- Soran stratejiler aynı çakışma için en fazla bir kez sorar; oturumda en fazla 2 kesinti yanıtlanır.

#### 4.6.1 S0 Naive (Eren)
- Çakışmaya bakmaz; bütün kısıtlar etkin kalır, planlayıcı sağlayabildiği kadarını sağlar.
- Hangi tarafın kazandığını mekan sırası belirler: çakışmayı fark etmeden birini sessizce seçen ajanı temsil eder. Alt taban.

#### 4.6.2 S1 Last Instruction Wins (Eren)
- Her çakışmada daha eski mesajdan gelen kısıt düşürülür; kimseye sorulmaz, LLM çağrısı yok.
- Basit ve bedava; adaletsizlik riski: son konuşan kazanır.

#### 4.6.3 S2 Hierarchy (Eren)
- Literatürdeki yaklaşım (Yang et al., 2026; Fan et al., 2026): rütbesi yüksek kullanıcının kısıtı kazanır.
- Eşit rütbede literatürde kural yok; bizim eklememiz: çakışan kullanıcılara (yalnızca onlara) bir kez "birinde anlaşır mısınız" diye sorulur.
- Yanıtlardan sonra çakışma sürerse son talimat geçerli olur (S1'e düşer). Deneylerde herkes eşit rütbede, yani S2 hep bu yoldan çalıştı.

#### 4.6.4 S3 LLM Compromise (Yusuf)
- LLM'e ortam bilgisi (tür başına fiyat/kapasite aralığı, kurallar, ilçeler, tarihler), tüm kısıtlar, çakışanlar ve herkesin o oturumda kaç kez vazgeçtiği verilir.
- LLM 1–2 somut seçenekli kısa bir mesaj yazar (orta değer, iki tarafın çekirdek isteğini koruyan alternatif); yalnızca çakışan kullanıcılara gönderilir.
- LLM ayrıca yapılandırılmış bir "orta değer" kısıtı ve "anlaşamazlarsa kim vazgeçsin" önerisi döndürür.
- Öneriden sonra çakışma sürerse: önce orta değer denenir (yalnızca ortamda uygulanabiliyorsa), olmazsa LLM'in seçtiği kişi vazgeçer, o da geçersizse son talimat.

#### 4.6.5 S4 Group Vote (Yusuf)
- Çakışma seçeneklere çevrilir (A, B, …; aynı istekler tek seçenek) ve *tüm gruba* oylama açılır, yalnızca çakışanlara değil.
- Yanıtlardan oy ayrıştırılır: çoğunlukta "VOTE: A", Borda'da "VOTE: B > A" (sıralama). Geçerli oy içermeyen yanıt çekimser sayılır.
- Çoğunluk: en çok oyu alan. Borda: sıralamadaki konuma göre puan toplamı.
- Eşitlikte: o oturumda daha çok vazgeçmiş olan kullanıcı kazanır, o da eşitse son talimat. Aynı çakışma için bir kez oylanır.

### 4.7 Simulated Users (Eren)
- Her kullanıcı bir LLM ile canlandırılır; sistem isteminde adı, kısa kişilik tanımı ve *gizli* tercihleri var (sert = vazgeçilmez, yumuşak = olsa iyi olur). Ajan bu tercihleri görmez.
- Davranış talimatı: sert tercihinden vazgeçme; yumuşak tercihte makul öneriyi kabul et; 1–2 kısa cümle, gerçek sohbet dili.
- Oturumun ilk mesajları senaryoda sabittir (her stratejide aynı girdi); simüle kullanıcı yalnızca ajan soru/öneri/oylama ile döndüğünde yanıt yazar.
- Yalnızca ajanın hedeflediği kullanıcılar yanıt verir (S2, S3: çakışanlar; S4: herkes). Kullanıcı sohbetin son 12 mesajını görür.
- Memnuniyet LLM'e sorulmaz; son plan kullanıcının gizli tercihleriyle ortamda karşılaştırılarak hesaplanır.

### 4.8 Evaluation Metrics (birlikte)
- Tanımlar Tablo 4.8'de; metinde üç grubu gerekçelendirin: etkinlik (görev başarısı), adalet (en düşük memnuniyet, fark), verimlilik (kesinti, mesaj, maliyet).
- En düşük memnuniyet neden adalet ölçüsü: ortalama yüksekken bir kişi tamamen kaybetmiş olabilir.
- İkili memnuniyetin sınırı: çakışmada bir taraf mutlaka kaybeder, bütçeyi 50 TL aşan plan ile 1000 TL aşan plan aynı puanı alır.
- Dereceli memnuniyet bu yüzden *ek* metrik: yalnızca aşılan sayısal sınırlarda (bütçe, kapasite, saat) sapmayla doğrusal azalan kısmi puan; kategorik kısıtlar yine ikili. Ana metrik ikili kaldı çünkü kısmi puanın ölçeği bizim seçimimiz.

### 4.9 Experimental Setup (Eren)
- Ana deney (Tablo 4.9): 300 senaryo × 6 strateji koşulu (S4 iki kuralla) = 1.800 koşu; hepsi hatasız tamamlandı.
- Dedektör oracle, sabit mesajların kısıtları altın: strateji farkı tespit ve çıkarım hatasıyla karışmasın diye. Simüle kullanıcı yanıtları ise çıkarıcıdan geçer.
- Son plan LLM'siz, deterministik seçilir: en çok sert kısıtı, eşitlikte en çok yumuşak ağırlığı sağlayan plan → stratejiler arası fark planlayıcı hatasından gelmez.
- Model Llama-3.3-70B (DeepInfra), sıcaklık 0, seed 42. 2.605 LLM çağrısı, 0,23 dolar, yaklaşık 30 dakika.
- Karşılaştırma eşleştirilmiş: her strateji aynı 300 senaryoda → Wilcoxon işaretli sıra testi, metrik başına Holm düzeltmesi.
- Ek deney (6.4): test kümesinin 46 senaryosu × 6 strateji × 3 dedektör = 828 koşu, 0,32 dolar.
- Değişkenlik notu: sıcaklık 0 ve sabit seed'e rağmen sağlayıcı aynı isteme her zaman aynı yanıtı vermiyor; aynı senaryo tekrar koşulduğunda simüle yanıtlar değişebiliyor. Tek seed ile koşuldu.

---

## 5. DIAGRAMS

### 5 giriş (birlikte)
- Beş diyagram var; kodun gerçek yapısından çizildi. Proje bir araştırma çerçevesi olduğu için "kullanıcı" hem grup üyesi hem deneyi koşan araştırmacı.

### 5.1 Use-Case (Yusuf)
- Şekilden önce: Şekil 5.1'in neyi gösterdiğini söyleyen bir cümle.
- Aktörler: grup üyesi (talimat verir, soruyu/öneriyi/oylamayı yanıtlar, planı alır), araştırmacı (senaryo üretir, deney koşar, sonuç analiz eder), LLM servisi (dış sistem).
- Ana senaryo: üyeler taleplerini yazar → ajan kısıtları çıkarır → çakışma bulunur → strateji uygulanır → plan sunulur.
- Alt senaryo 1 (revizyon): aynı kişi fikrini değiştirir → yeni talep geçerli, soru yok.
- Alt senaryo 2 (oylama): çakışma tüm gruba oylanır → oylar sayılır → kaybeden kısıt düşer.
- Alt senaryo 3 (çakışma yok): ajan kesintisiz plan üretir.

### 5.2 Class (Eren)
- Şekilden önce bir cümle. Sonra:
- İki soyut sınıf genişleme noktası: `ConflictDetector` (oracle, kural, LLM, DeBERTa) ve `CoordinationStrategy` (S0–S4). Yeni yöntem eklemek = yeni alt sınıf.
- `PlannerAgent` bir çıkarıcı, bir dedektör, bir strateji ve mekan veritabanını bir araya getirir (bileşim).
- `Episode` bir senaryoyu ajan ve simüle kullanıcılarla oynatır, `RunResult` üretir.
- Veri sınıfları (Session, Message, Constraint, Conflict, Action, EventPlan) tek dosyada tanımlı ve tüm modüller onları kullanır.
- Tüm LLM çağrıları tek `LLMClient` üzerinden → sağlayıcı değiştirmek tek ayar.

### 5.3 Activity (Eren)
- Döngü: mesaj oturuma eklenir → kısıtlar çıkarılır (ya da altın kısıt) → dedektör çalışır → strateji eylem döndürür.
- Karar noktası: eylem kesinti mi? Hayırsa (devam / kısıt düşür) sıradaki mesaja geçilir. Evetse ajan mesajı sohbete eklenir, hedef kullanıcılar yanıtlar, yanıtlar aynı döngüden geçer.
- Sınırlar: en fazla 2 yanıtlanan kesinti, en fazla 20 mesaj.
- Mesajlar bitince plan seçilir, metrikler hesaplanır.

### 5.4 Sequence (Eren)
- İki kullanıcılı, çakışmalı bir oturum: A talebini yazar → ajan çıkarır, çakışma yok → B çelişen talebi yazar → dedektör çakışmayı bildirir → strateji soru/öneri eylemi döndürür → ajan iki kullanıcıya yazar → yanıtlar gelir → strateji kısıt düşürür → plan.
- Hangi nesnenin hangisini çağırdığını sırayla anlat (Episode → PlannerAgent → Extractor → Detector → Strategy → SimulatedUser).

### 5.5 Database (Yusuf)
- İlişkisel veritabanı yok; veriler pydantic şemalarıyla JSON/JSONL dosyalarında. Diyagram bu veri modelini gösterir; şablondaki "database diagram" karşılığı.
- Scenario 1–N UserPersona, Message, Constraint, ConflictLabel içerir; Constraint bir Message'a ve bir kullanıcıya bağlı; ConflictLabel iki mesajı/kısıtı bağlar; RunResult bir senaryoya, stratejiye ve dedektöre bağlı; plan bir Venue'ya işaret eder.

---

## 6. FINDINGS AND RESULTS

### 6 giriş (birlikte)
- Sıra: önce çıkarıcı (6.1), tespit (6.2, RQ1), strateji karşılaştırması (6.3, RQ2), dedektörün stratejilere etkisi (6.4).

### 6.1 Constraint Extraction (Eren)
- Tablo 6.1: yerel 8B model 228 mesajda öznitelik P/R 1,00/0,95, tam eşleşme 0,91/0,86.
- 70B model 1.378 mesajın hepsinde özniteliği doğru buldu (1,00/1,00); tam eşleşme 0,946.
- 70B'de kalan hatalar öznitelikte değil değer/operatör yazımında (ör. tek değeri tek öğeli liste olarak yazma); anlamı değiştirmeyen biçim farkları.
- Sonuç: çıkarıcı sonraki adımlar için yeterli; kural tabanlı dedektör çıkarılmış kısıtlarla da aynı sonucu veriyor (Tablo 6.2).

### 6.2 Conflict Detection (Eren)
- Tablo 6.2 (300 senaryo, 150 çakışan çift): kural tabanlı hem altın hem çıkarılmış kısıtlarla P = R = F1 = 1,000.
- Zero-shot LLM: P 0,634, R 0,947, F1 0,759. 82 yanlış alarm, 8 kaçırma. Yanlış alarmların 31'i near-miss (aynı öznitelikten söz eden ama bağdaşan talepler). Bulduklarında tür doğruluğu 0,923.
- Tablo 6.3 ve Şekil 6.1 (46 görülmemiş senaryo, 24 çakışan çift): DeBERTa P 0,889, R 1,000, F1 0,941 — 3 yanlış alarm (üçü de near-miss), kaçırma yok.
- Aynı kümede zero-shot LLM F1 0,687 (20 yanlış alarm, 1 kaçırma).
- Eğitilmemiş NLI modeli kullanılamaz: eşik 0,5'te 199 yanlış alarm (F1 0,180); eşik 0,99'da F1 0,571. İnce ayar gerekli.

#### 6.2.1 Paraphrase (Eren)
- Test mesajları bir LLM'e yeniden yazdırıldı: 217 mesajın 200'ü değişti; anlam korunmuş mu diye hakem model kontrol etti.
- Tablo 6.4: kural tabanlı 1,000 → 0,979; DeBERTa 0,941 → 0,880; zero-shot LLM 0,687 → 0,700.
- DeBERTa şablon cümlelere kısmen bağımlı ama düşüş sınırlı (duyarlılık 0,917).
- Kısıt: hakem model bazı anlam kaymalarını kaçırdı; düşüşün bir kısmı dedektörden değil, yeniden yazımın etiketi bozmasından olabilir.

### 6.3 Strategy Comparison (birlikte)
- Tablo 6.5 ve Şekil 6.2 (n = 300): görev başarısı hepsinde yüksek (0,960–0,997); en düşük S0 (0,960), sonra S3 (0,980).
- Ortalama memnuniyet 0,890 (S0) – 0,913 (S1); en düşük memnuniyet 0,680 (S0) – 0,741 (S1).
- S1 hiçbir kesinti olmadan en yüksek memnuniyeti aldı; soran stratejiler S1'i geçemedi.

#### 6.3.1 Cross-user conflict senaryoları (birlikte)
- 300 senaryonun 113'ünde kullanıcılar arası çakışma var (direct, range, indirect); gerisi revizyon ya da çakışmasız.
- Tablo 6.6: bu altkümede en düşük memnuniyet 0,240–0,312'ye düşüyor (bir taraf kaybediyor); fark 0,69–0,76.
- S0 burada görev başarısında 1,000; genel tablodaki 0,960 revizyon senaryolarından geliyor (S0 aynı kişinin eski talebini de tutuyor). Şekil 6.3 ve 6.4 türlere göre dağılımı gösterir.
- S3 bu altkümede en düşük görev başarısı (0,947).

#### 6.3.2 Fairness and graded satisfaction (Yusuf)
- Şekil 6.5: dereceli ölçümde değerler biraz yükseliyor (ör. çakışmalı senaryolarda S1 0,312 → 0,358, S3 0,274 → 0,329) ama sıralama değişmiyor.
- S3'ün orta değeri ikili ölçümde iki tarafı da "sağlanmadı" yapabiliyor; dereceli ölçüm bunu kısmen ödüllendiriyor, yine de S1'i geçirmiyor.
- Şekil 6.6: grup büyüklüğüne göre en düşük memnuniyet (2, 3, 4 kişi) — değerleri `data/by_group_size.csv`'den okuyun.

#### 6.3.3 Efficiency and cost (Eren)
- Şekil 6.7: S0 ve S1 sıfır kesinti, oturum başına 4,59 mesaj. S2–S4: 0,38–0,43 kesinti, 5,74–6,34 mesaj.
- Çakışmalı senaryolarda fark büyüyor: yaklaşık 1 kesinti, 8–9,6 mesaj (S0/S1: 5,0). S4 en çok mesajı üretiyor çünkü tüm grup yanıtlıyor.
- Tablo 6.7: S0/S1 strateji tarafında LLM kullanmıyor (0 token). 300 senaryo için S2 0,037 $, S3 0,064 $, S4 çoğunluk 0,062 $, S4 Borda 0,069 $. Ortalama süre 5,4–11,0 sn; en yavaş S3.
- Not: bu maliyet simüle kullanıcı yanıtlarını da içeriyor; gerçek kullanımda o kısım olmaz.

#### 6.3.4 Behaviour of the interactive strategies (Yusuf)
- Olgular notta ve `data/extra_stats.json`'da: 113 senaryoda kesinti; nihai memnuniyet S1'den farklı çıkan senaryo sayıları S2 59, S3 64, S4 çoğunluk 60, S4 Borda 51.
- Oylama: çoğunlukta 119 oylama, 369 yanıtın 292'si geçerli oy (%79), 14 oybirliği; Borda'da 128 oylama, 398 yanıtın 329'u geçerli (%83), 5 oybirliği.
- Neredeyse tüm oylamalar 2 seçenekli (Borda'da yalnızca 5 tanesi 3–4 seçenekli) → iki kural pratikte aynı; 26 senaryodaki fark simüle yanıtların değişmesinden.
- Geçersiz oyların nedenini yazmadan önce `results/2026-12-17_h8_strategies/transcripts.jsonl` içinden birkaç örneğe bakın (yerel pilotta görülen: kullanıcı oy vermek yerine kendi talebini tekrar ediyor); doğrulanmadı.

#### 6.3.5 Statistical tests (birlikte)
- Yöntem: eşleştirilmiş Wilcoxon işaretli sıra testi, metrik başına Holm düzeltmesi; 120 karşılaştırmanın 39'u anlamlı (p < 0,05). Tablo 6.8 seçilmişleri gösterir.
- Anlamlı olanlar: S1, S2, S3 en düşük memnuniyette S0'dan iyi; dereceli ölçümde S1–S4'ün hepsi S0'dan iyi; S2–S4 kesintide S0 ve S1'den fazla (etki büyüklüğü 0,95–0,99).
- Anlamlı *olmayanlar*: S2, S3, S4'ün hiçbiri memnuniyette S1'den farklı değil.
- Etki büyüklüğü r sütununu da yorumlayın (memnuniyette 0,45–0,55: orta-büyük).

### 6.4 Effect of the Conflict Detector (Eren)
- Düzen: 46 test senaryosu × 6 strateji × 3 dedektör (oracle, DeBERTa, zero-shot LLM) = 828 koşu, hatasız. Kısıtlar altın; fark yalnızca dedektörden.
- Mesaj düzeyindeki dedektörler hangi kısıtın çakıştığını söylemez; çakışma iki mesajın ortak öznitelikli kısıtlarına eşlendi.
- Tablo 6.9: S0 dedektörden etkilenmez (kullanmıyor) — üç satır aynı, kontrol işlevi görür.
- DeBERTa oracle'a yakın: S1 görev başarısı 1,000 → 0,978, en düşük memnuniyet 0,690 → 0,668; ama kesinti artıyor (S2: 0,41 → 0,67) çünkü yanlış alarmlar gereksiz soru doğuruyor.
- Zero-shot LLM ile belirgin düşüş: S1 görev başarısı 0,848, en düşük memnuniyet 0,538; S2 kesintisi 0,98 (oracle'ın iki katından fazla). Yanlış alarm sessiz stratejide (S1) geçerli bir kısıtı siliyor.
- Soran stratejiler yanlış alarma daha dayanıklı: zero-shot LLM ile S2 0,935, S1 0,848 (Şekil 6.8, 6.9).
- 360 karşılaştırmanın 52'si anlamlı; örneklem 46 senaryo → sonuç yön gösterici.

---

## 7. DISCUSSION

### 7 giriş (birlikte)
- İki soruya göre düzenli: 7.1 tespit (RQ1), 7.2 stratejiler (RQ2), 7.3 sınırlılıklar.

### 7.1 Conflict Detection (Eren)
- RQ1'in yanıtı: bu alanda çakışmalar çok yüksek doğrulukla tespit edilebiliyor; ama yöntem seçimi belirleyici.
- Kural tabanlı neden kusursuz: alan kapalı (8 öznitelik, bilinen değerler), çıkarıcı güçlü, kurallar ortamın kurallarıyla aynı. Yeni alanda kuralların yeniden yazılması gerekir → genellenebilirliği düşük.
- Zero-shot LLM neden zayıf: duyarlılığı yüksek, kesinliği düşük — aynı konudan söz eden bağdaşır talepleri (near-miss) çakışma sanıyor. ConInstruct (He et al., 2026) ile karşılaştırın; o çalışmanın bulgusunu literatür tablonuzdaki kendi özetinizden alın (ben makaleden doğrulamadım).
- DeBERTa: küçük, yerel, LLM çağrısı gerektirmeyen bir model 204 pozitif örnekle LLM'i geçti; near-miss örneklerle eğitim yanlış alarmı azaltıyor. Paraphrase testindeki düşüş şablon bağımlılığını gösteriyor.
- 6.4 ile bağ: tespit hatası stratejiye taşınıyor; yanlış alarmın bedeli sessiz stratejide yanlış kısıt silmek, soran stratejide gereksiz soru.
- Çekince: test kümesinde yalnızca 24 pozitif çift var; tek yanlış alarm kesinliği birkaç puan oynatır.

### 7.2 Coordination Strategies (Yusuf)
- RQ2'nin yanıtı: çakışmayı ele alan her strateji S0'dan iyi; ama soran stratejiler (S2–S4) S1'den daha adil çıkmadı ve daha pahalı.
- Olası nedenler: (1) ikili memnuniyette çakışmanın bir kaybedeni olmak zorunda — tavan etkisi; (2) simüle kullanıcılar sert tercihinden vazgeçmiyor, soru sonucu değiştirmiyor; (3) oylamaların neredeyse hepsi 2 seçenekli, 2–4 kişilik grupta oylama da "bir taraf kazanır" demek.
- S3'ün düşük görev başarısı: LLM'in orta değeri bazen iki tarafın sert kısıtını birden bozuyor.
- Literatürle bağ: hiyerarşi tabanlı çalışmalar (Yang et al.; Fan et al.) adaleti ölçmüyor; MUCA (Mao et al.) ve Papachristou et al. grup kararında katılımı öne çıkarıyor — bizim ölçtüğümüz sonuç adaleti, algılanan adalet değil. Algı RQ3 ile GP2'de ölçülecek; S2–S4'ün asıl faydası orada çıkabilir.

### 7.3 Limitations (birlikte)
- Simüle kullanıcılar gerçek insan gibi pazarlık etmiyor; memnuniyet hesaplanan bir değer, beyan değil.
- Tek alan, üretilmiş mekanlar, şablon tabanlı İngilizce senaryolar.
- Ana strateji deneyi oracle dedektör ve altın kısıtlarla; gerçek dedektörlü deney küçük (46 senaryo).
- LLM yanıtları koşudan koşuya değişiyor; tek seed, tek model.
- Dereceli memnuniyetin ölçeği (ör. saat için 4 saat toleransı) bizim seçimimiz.
- Etiket uyumu 50 senaryoda ölçüldü.

---

## 8. CONCLUSION (birlikte)
Sırayla, her biri 1–2 cümle:
1. Eşit yetkili çok kullanıcılı ajanlar için tespit + koordinasyon çerçevesi ve 300 senaryoluk etiketli veri seti kuruldu.
2. Tespit: kural tabanlı 1,000; ince ayarlı DeBERTa 0,941; zero-shot LLM 0,687–0,759 F1.
3. Strateji: çakışmayı ele almak S0'a göre anlamlı kazanç; soran stratejiler S1'e göre anlamlı fark yaratmadı, kesinti ve maliyet ekledi.
4. Tespit kalitesi strateji sonucunu doğrudan etkiliyor; soran stratejiler yanlış alarma daha dayanıklı.

Gelecek çalışma (GP2): gerçek dedektörle tam ölçekli uçtan uca deney; gerçek kullanıcı çalışması (RQ3, algılanan adalet ve kontrol); 3+ seçenekli çakışmalar (oylama kurallarının ayrışacağı durum); yeni alanlar; etiketleme kılavuzu v2; birden çok seed/model.

---

## Ön sayfalar

### Abstract (birlikte, en son)
200–500 kelime, dört parça: (1) sorun — 2 cümle; (2) ne yapıldı — ortam, veri seti, 3 dedektör, 5 strateji, simüle kullanıcılar; (3) sonuç — Bölüm 8'deki dört madde, sayılarıyla; (4) anlamı ve GP2. Atıf ve kısaltma açıklaması olmadan.

### Özet
Abstract'ın Türkçesi; kendi çevirinizle. Başlıktaki "BDM" (büyük dil modeli) bir öneri; isterseniz "LLM" bırakın.

### Preface
Danışmana teşekkür; istenirse aileye/arkadaşlara. 3–4 cümle.
