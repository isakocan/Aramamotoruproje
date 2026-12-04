# Demo rehberi (14 / 21 Aralık)

## Başlatma (demodan önce)
```bash
source .venv/bin/activate
streamlit run app.py
```
Hızlı gösterim için kenar çubuğunda **Veri oranı %10** seç (≈2 dk). Tam veri ≈6–8 dk sürer.

## 4–5 dakikalık akış
1. **Dataset Manager**: 103.920 yorum, dengesiz dağılım, "Veri kalitesi" sekmesi ('n' hatası, tekrarlar).
2. **Workflow Runner**: örnek görevi yaz → ana ajan planı sorar → `evet` → ajan kartları sırayla döner →
   outlier sorusu → `evet` → bitince özet. Sağdaki zaman çizelgesinde başlatma mesajları ve raporlar, altta LLM çağrıları.
3. **Results & Analysis**: kartlar, karşılaştırma, confusion matrix, örnek tahminler, dışa aktarma.

## Hocanın isteyebileceği değişiklikler

| İstek | Nasıl | Nerede |
|---|---|---|
| Bir parametreyi değiştir, tekrar çalıştır | Sohbete yaz: "k-NN için k=5 ve 11 dene, son iki ajanı tekrar çalıştır" | ana ajan `update_config` kullanır |
| Aynısını dosyadan | `config.yaml` → `algorithms.knn.grid.n_neighbors: [5, 11]` | sonra "Yeni iş akışı" |
| Veri miktarı | kenar çubuğu "Veri oranı" ya da `filtering.per_class` | |
| Bir ajanı kapat | kenar çubuğundaki anahtar ya da `agents.enabled.outlier_detection: false` | Outlier kapalıysa eğitim tüm veriyle yapılır |
| Outlier eşiği | `outliers.length_iqr_k` (3 → 1.5 daha çok outlier), `outliers.contradiction.min_gap` | |
| Algoritma ekle/çıkar | `algorithms.naive_bayes.enabled: true` (4. algoritma hazır) | |
| Ajan raporuna alan ekle | İlgili tool'un `save_report(...)` sözlüğüne alanı ekle (`src/tools/<görev>.py`), istersen `src/agents/task_agents.py` içindeki `PROMPTS[...]` "Report:" listesine yaz | rapor GUI'de "Rapor ve tool sonucu" kutusunda görünür |
| Ajanın talimatını/prompt'unu değiştir | `src/agents/task_agents.py` → `PROMPTS`; ana ajan: `src/agents/orchestrator.py` → `MAIN_PROMPT` | |
| Ana ajan modeli | kenar çubuğu "Ana ajan modeli" ya da `llm.main_model` | |
| Min. kelime sayısı | `filtering.min_words` | |
| Feature sayısı | `features.select_k` (5000) | |

**Örnek: Filtering raporuna "ortalama kelime sayısı" eklemek** – `src/tools/filtering.py` içinde `save_report(run_dir, 2, {...})`
sözlüğüne `"mean_words_train": round(float(train["n_words"].mean()), 2),` satırını ekle. Tool sonucu otomatik olarak ana ajana ve
GUI'ye gider; sayı kontrolü de bu yeni sayıyı tanır.

## Sohbette sorulabilecekler
- Sonuç soruları ("en iyi model hangisi?", "kullanılan algoritmalar nelerdi?") → ana ajan `previous_results` ile son çalıştırmadan cevaplar, plan sormaz.
- "Decision tree'nin kurallarını göster" → `show_tree_rules` ağacın ilk seviyelerini ve en önemli öznitelikleri verir. Aynısı Results ekranında **Karar ağacı** sekmesinde.
- Olmayan bir şey (ör. "SVM dene") → olmadığını söyler, Naive Bayes'i açmayı önerir.
- Sohbet takılırsa kenar çubuğundaki **Yeni iş akışı** her zaman çalışır.

## Etkisini açıklarken
- **k büyüdükçe** (k-NN) gürültü azalır, sonuç önce iyileşir sonra yavaş düşer; tahmin süresi k'dan neredeyse bağımsız (bütün mesafeler zaten hesaplanıyor).
- **max_depth küçülürse** ağaç basitleşir: hızlı ama zayıf; çok büyürse ezberler.
- **n_estimators artınca** RF yavaşça iyileşir, süre doğrusal artar.
- **Outlier kapalıysa** eğitim verisi ~1.100 satır büyür; etkisi küçük (deney 9.5).
- **Veri azalınca** bütün algoritmalar kötüleşir, en çok k-NN etkilenir; k-NN'in bellek/tahmin süresi eğitim boyutuyla doğrusal büyür.
