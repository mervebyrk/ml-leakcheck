# ml-leakcheck — Mimari ve Klasör Yapısı

## 1. Önerilen GitHub Repo Yapısı
```text
ml-leakcheck/
├── .github/
│   └── workflows/
│       ├── ci.yml                 # Lint (ruff), test (pytest), build
│       └── example-leak-gate.yml  # Kullanıcılara örnek PR sızıntı raporu workflow'u
├── src/
│   └── ml_leakcheck/
│       ├── __init__.py
│       ├── core/
│       │   ├── report.py          # LeakageReport, CheckResult (PASS/WARN/FAIL)
│       │   └── runner.py          # Tüm kontrolleri orkestre eden ana motor
│       ├── checks/
│       │   ├── overlap.py         # Exact duplicate & entity/group overlap
│       │   ├── temporal.py        # Cutoff date & expanding-window fold checks
│       │   ├── target.py          # Yüksek korelasyon / tek-öznitelik AUC taraması
│       │   └── adversarial.py     # Train vs. Test adversarial validation + feature importance
│       ├── static/
│       │   └── ast_scanner.py     # Split öncesi fit/fit_transform yakalayıcı (AST)
│       ├── pytest_plugin.py       # pytest fixture & assertion yardımcıları
│       ├── formatters/
│       │   ├── terminal.py        # Rich tablo çıktısı
│       │   └── markdown.py        # GitHub PR yorumu için Markdown raporu
│       └── cli.py                 # `ml-leakcheck scan ...` CLI arayüzü
├── tests/
│   ├── test_overlap.py
│   ├── test_temporal.py
│   ├── test_target.py
│   ├── test_adversarial.py
│   └── test_ast_scanner.py
├── examples/
│   └── leaky_vs_clean_demo.py
├── pyproject.toml
└── README.md
```

## 2. Çekirdek API Tasarımı

### Python / `pytest` Kullanımı
```python
from ml_leakcheck import check_leakage

def test_no_data_leakage(train_df, test_df):
    report = check_leakage(
        train=train_df,
        test=test_df,
        target="is_fraud",
        time_col="event_timestamp",
        entity_col="customer_id",
        adversarial_auc_threshold=0.60,
    )
    assert report.passed, report.to_markdown()
```

### CLI Kullanımı
```bash
ml-leakcheck check-data --train data/train.parquet --test data/test.parquet --target label --time-col created_at --format markdown > leakage_report.md
ml-leakcheck scan-code src/pipeline.py
```

## 3. Teknik Kararlar
- **Hafiflik:** Core paket yalnızca `pandas`, `numpy`, `scikit-learn` bağımlılıklarını kullanır; `rich` ve `lightgbm` opsiyonel (`pip install ml-leakcheck[all]`) tutulur.
- **Deterministiklik:** Adversarial validation sabit `random_state` ve hızlı alt örnekleme (ör. max 20.000 satır) ile CI süresini birkaç saniyede tutar.
- **Standart Çıktı:** Her kontrol `PASS`, `WARN` veya `FAIL` durumu, sayısal metrik ve sızıntıya yol açan sütun/satır önerisi döner.
