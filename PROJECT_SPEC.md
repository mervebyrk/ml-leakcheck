# ml-leakcheck — Proje Şartnamesi (Spec)

## 1. Proje Özeti
**ml-leakcheck**, makine öğrenmesi (tabular ve zaman serisi) projelerinde veri sızıntısını (*data leakage*) hem veri seti düzeyinde (çalışma zamanı / runtime) hem de kod düzeyinde (statik AST analizi) otomatik yakalayan hafif bir Python kütüphanesi, CLI aracı ve `pytest` eklentisidir.

## 2. Çözdüğü Problem
- Veri sızıntısı, ML modellerinin doğrulama (validation) aşamasında yapay olarak çok yüksek skorlar üretmesine ancak üretim ortamında başarısız olmasına yol açan en yaygın hatalardan biridir.
- Mevcut doğrulama araçları ya şema/kalite odaklıdır (Great Expectations, Pandera) ya da ağır/kurumsal izleme platformlarına evrilmiştir (Evidently, Deepchecks).
- Geliştiricilerin CI/CD (GitHub Actions) hattına tek satırla ekleyebileceği, `pytest` ile doğal çalışan, hızlı ve ML sızıntısına odaklanan modern bir açık kaynak araç eksikliği vardır.

## 3. Rakip Analizi & Konumlandırma
| Araç | Odak | Boşluk / Farkımız |
| :--- | :--- | :--- |
| **Deepchecks** | Kapsamlı veri/model doğrulama | Kurulumu ağır; güncel odağı kurumsal LLM değerlendirmesi. |
| **Evidently AI** | Üretim izleme ve drift | Eğitim öncesi/CI `pytest` sızıntı kapısı olarak tasarlanmamış. |
| **Great Expectations / Pandera** | Veri şeması ve tip kontrolü | Target leakage, temporal leakage ve split sızıntılarını kapsamaz. |
| **dslinter** | Pandas/sklearn Pylint eklentisi | 2022'den beri arşivlenmiş (bakımsız). |

## 4. MVP Kapsamı (v0.1.0)
1. **Duplicate & Overlap Check:** Train ve test setleri arasında birebir kopya satırların ve aynı grup/entity kimliklerinin (`customer_id`, `user_id` vb.) çakışma tespiti.
2. **Temporal Leakage Check:** Zaman sütunu verildiğinde test setindeki minimum tarihin train setindeki maksimum tarihten önce olup olmadığının ve expanding-window fold sınırlarının kontrolü.
3. **Target Leakage Check:** Hedef değişkenle şüpheli derecede yüksek korelasyon/mutual information gösteren veya tek başına aşırı yüksek tek-değişkenli AUC üreten özniteliklerin raporlanması.
4. **Adversarial Validation Dedektörü:** Train ve test setlerini ayırmaya çalışan hafif bir model (LightGBM/RandomForest) ile `AUC > 0.60` durumunda sızıntıyı ele veren ilk N özniteliğin listelenmesi.
5. **Statik Kod (AST) Tarayıcısı:** `StandardScaler`, `TargetEncoder`, `Imputer`, `SMOTE` gibi dönüştürücülerin `train_test_split` öncesinde tüm veri setine `.fit()` / `.fit_transform()` edilmesini yakalama.
6. **`pytest` Entegrasyonu & GitHub Actions PR Raporu:** `assert_no_leakage(...)` yardımcı fonksiyonları ve CI çalıştığında PR altına kırmızı/yeşil Markdown özet tablo bırakan hazır workflow şablonu.

## 5. Başarı Kriterleri
- `pip install ml-leakcheck` ile PyPI üzerinden kurulabilir olması.
- %85+ test kapsaması (`pytest-cov`) ve sıfır harici ağır bağımlılık (core için yalnızca `numpy`, `pandas`, `scikit-learn`).
- Gerçek bir sızıntılı vs. temiz veri senaryosunda (ör. F1 yarış verisi veya kredi riski örneği) çalışan uçtan uca örnek notebook ve GitHub Actions demosu.
