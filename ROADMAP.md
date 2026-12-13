# ml-leakcheck — Geliştirme Yol Haritası & Yayın Planı

## Hafta 1: Çekirdek Motor & Veri Kontrolleri
- [ ] `pyproject.toml` (hatchling veya setuptools + ruff + pytest) kurulumu.
- [ ] `LeakageReport` ve `CheckResult` veri yapılarının yazılması.
- [ ] `overlap.py` (duplicate + entity overlap) ve `temporal.py` (cutoff + fold) modüllerinin tamamlanması.
- [ ] `target.py` (tek-öznitelikli AUC / korelasyon eşik kontrolü) ve `adversarial.py` modüllerinin yazılması.
- [ ] Birim testlerinin (sentetik sızıntılı & temiz veri setleriyle) yazılması.

## Hafta 2: Statik AST Tarayıcı, CLI & `pytest` Eklentisi
- [ ] `ast_scanner.py`: `train_test_split` öncesi `.fit()` / `.fit_transform()` tespiti.
- [ ] `cli.py` ve `formatters/markdown.py` (GitHub Actions PR yorum formatı).
- [ ] `pytest_plugin.py` entegrasyonu ve dokümantasyon.
- [ ] Örnek repo/workflow eklenmesi ve PyPI `v0.1.0` yayını.

## LinkedIn & GitHub Yayın Kurgusu
- **Hikâye Açısı:** *"2024 F1 yüksek lisans tezimdeki veri sızıntısını temizlerken yazdığım testleri herkesin CI/CD hattına tek satırla ekleyebileceği açık kaynak bir Python paketine dönüştürdüm."*
- **Görsel Kanca:** 4 slaytlık sade PDF carousel (1. Sızıntı neden sessiz bir katildir? 2. Adversarial Validation + AST taraması nasıl çalışır? 3. GitHub PR'da kırmızı/yeşil rapor ekran görüntüsü 4. `pip install ml-leakcheck` + 5 satır kod).
- **Yorum Sorusu:** *"Ekibinizde zaman serisi veya tablo verilerinde veri sızıntısını üretimden önce yakalamak için CI hattında hangi kontrolleri koşuyorsunuz?"*
