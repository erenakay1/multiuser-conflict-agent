# 0002 — H3 sonrası tasarım kararları

- **Tarih:** 2026-11-16
- **Durum:** Kabul edildi (1, 2, 3); 3. madde 2026-12-01'de karara bağlandı
- **Karar verenler:** Eren Akay, Yusuf Daşdemir

## 1. S2 (yetki hiyerarşisi): eşit yetkide kullanıcılara sor
Harness-MU'da eşit yetki için eşitlik bozma kuralı yok (`mediator.py`: `auth >= max_auth` olan
herkes "follow" alır; çakışma çözülmeden kalır). S2'de en yüksek `rank`'teki kullanıcıların
kısıtları çakışırsa strateji `ActionType.ASK_CLARIFICATION` döndürür. Bu, Harness-MU'ya değil
bize ait bir eklentidir ve raporda öyle belirtilir.
Uygulama (H4, `strategies/s2_hierarchy.py`): aynı çakışma (kullanıcılar + öznitelikler) için
en fazla bir kez sorulur; yanıtlardan sonra çakışma sürerse son talimat geçerli sayılır (S1).
Aynı kullanıcının iki kısıtı çakışırsa (revizyon) sorulmaz, yeni talimat geçerlidir.

## 2. Öneri cümleleri yumuşak (soft) kısıttır
"How about X?" / "I vote for X" biçimindeki öneriler `Strength.SOFT` olarak üretilir ve
çıkarılır. Gerekçe: etiketleyici notu (sc-0010) ve kısıt çıkarıcının bu mesajları kısıt
saymaması. Çakışma etiketleri değişmez (çakışma tanımı güçten bağımsız: ikisini birden sağlayan
plan yok); değişen, görev başarısı ve memnuniyet hesabıdır.
Uygulama: H4, senaryo üreteci v1 (`sim/templates.py` + `sim/scenario_generator.py`).

## 3. Deney modeli: DeepInfra, Llama-3.3-70B-Instruct-Turbo
Geliştirme Ollama ile sürer (`LLM_PROVIDER=ollama`, `DEV_MODEL=llama3.1:8b`). Raporlanacak
deneyler DeepInfra üzerinden `meta-llama/Llama-3.3-70B-Instruct-Turbo` ile koşulur
(`LLM_PROVIDER=deepinfra`, `EXPERIMENT_MODEL`). OpenAI kullanılmaz.
- **Neden bu model:** açık ağırlıklı, geliştirmedeki Llama 3.1 8B ile aynı aile; 128k bağlam;
  JSON çıktı desteği. Fiyat (2026-12-01): girdi $0.10, çıktı $0.32 / 1M token.
- **Neden Turbo:** `meta-llama/Llama-3.3-70B-Instruct` DeepInfra'da artık yok (sayfa 404);
  listede yalnızca Turbo sürümü var.
- **Ucuz alternatif:** `meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` ($0.02 / $0.04).
- **Uygulama (H4):** `LLMClient`'a `deepinfra` sağlayıcısı eklendi (OpenAI uyumlu uç nokta
  `https://api.deepinfra.com/v1/openai`, anahtar `.env` içinde `DEEPINFRA_API_KEY`).
- **Maliyet:** H4–H5 koşularının tamamı $0.25 tuttu. API ile toplu koşudan önce tahmin ve onay
  kuralı (CLAUDE.md) geçerliliğini korur.
