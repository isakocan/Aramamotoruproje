# BLM3120 Dönem Projesi – Türkçe Yorumlarda Yıldız Tahmini (Multi-Agent)

Türkçe e-ticaret yorumlarından (MüşteriYorumları) 1–5 yıldız tahmini yapan, smolagents ile yazılmış çok ajanlı veri bilimi uygulaması.

- **Grup:** İsa Koçan (22011056), Bilal Efe Uysal (22011031)
- **Algoritmalar:** Decision Tree (baseline) / k-NN / Random Forest
- **LLM:** NVIDIA Build – Nemotron 3.5 Lightning (OpenAI uyumlu API)
- **GUI:** Streamlit (3 ekran)
- **Rapor:** [report/report.pdf](report/report.pdf)

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "NVIDIA_API_KEY=nvapi-..." > .env      # build.nvidia.com'dan ücretsiz anahtar
```

Veri seti ilk çalıştırmada Hugging Face'ten `data/raw/` klasörüne otomatik iner.

## Çalıştırma

| Ne | Komut |
|---|---|
| Arayüz (3 ekran) | `streamlit run app.py` |
| Ajanlarla, terminalden | `python -m src.agents.cli` (`--fraction 0.1` hızlı deneme, `--auto evet evet` soruları otomatik cevaplar) |
| LLM'siz pipeline | `python -m src.pipeline --fraction 0.1` |
| Performans deneyleri | `python -m src.experiments` → `experiments/` |
| Testler | `pytest -q` |

## Nereyi değiştirmeli? (demo için)

Bütün parametreler [config.yaml](config.yaml) içinde: veri oranı, sınıf başına örnek, TF-IDF boyutları, outlier eşikleri, algoritma grid'leri, LLM modeli, ajanları açıp kapama (`agents.enabled`).
Arayüzdeki kenar çubuğundan da veri oranı, ana ajan modeli ve ajan aç/kapa değiştirilebilir; sohbetten de istenebilir ("k-NN için k=5 ve 11 dene, son iki ajanı tekrar çalıştır").

| Dosya | İçerik |
|---|---|
| `src/tools/*.py` | 6 görevin tool'ları (bütün hesaplar burada) |
| `src/agents/task_agents.py` | görev ajanlarının prompt'ları ve tool sarmalayıcıları |
| `src/agents/orchestrator.py` | ana ajan, kuralları, `Session` |
| `src/agents/checks.py` | "sayılar tool'dan gelmeli" kontrolü |
| `gui/` | Streamlit ekranları |

Her çalıştırma `runs/<zaman>-<etiket>/` klasörüne yazılır: ara dosyalar, `reports/*.json`, `workflow_log.jsonl` (ajan mesajları), `llm_calls.jsonl` (her LLM çağrısı).

> `.env` dosyası repoda yok; NVIDIA API key'i herkes kendi `.env` dosyasına koyar.
