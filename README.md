# DDoS Trafiği Anomali Tespiti - Autoencoder ve Isolation Forest Karşılaştırması

Bu proje, DDoS ağ trafiğinde normal trafik ile saldırı trafiğini ayırmak için iki etiketsiz/anomali tespiti yaklaşımını karşılaştırır:

1. **Isolation Forest**
2. **Autoencoder**

## Veri yerleşimi

`.parquet` dosyalarını şu klasöre koy:

```text
data/raw/
```

Kod dosya adlarına göre train/test ayrımı yapar:

```text
*-training.parquet  -> eğitim
*-testing.parquet   -> test
```

Örnek:

```text
data/raw/DNS-testing.parquet
data/raw/LDAP-training.parquet
data/raw/MSSQL-training.parquet
data/raw/Syn-testing.parquet
data/raw/UDP-training.parquet
```

## Önemli metodoloji

Bu proje veri sızıntısını azaltmak için modelleri yalnızca **training dosyalarındaki BENIGN/normal trafik** ile eğitir. Test aşamasında ise testing dosyalarındaki normal ve saldırı trafiği birlikte değerlendirilir.

Bu yaklaşım anomali tespiti mantığına uygundur: model normal davranışı öğrenir, normalden sapan trafik örneklerini anomali/saldırı olarak işaretler.

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python src/run_experiment.py --config config.yaml
```

## Üretilen çıktılar

### Temel sonuçlar

```text
outputs/reports/metrics_comparison.csv
outputs/reports/classification_report_isolation_forest.txt
outputs/reports/classification_report_autoencoder.txt
outputs/reports/predictions.csv
```

### Geliştirilmiş analizler

```text
outputs/reports/data_summary.csv
outputs/reports/label_distribution.csv
outputs/reports/file_distribution.csv
outputs/reports/per_attack_label_metrics.csv
outputs/reports/per_source_file_metrics.csv
outputs/reports/autoencoder_threshold_sweep.csv
outputs/reports/top_reconstruction_error_features.csv
outputs/reports/experiment_interpretation.txt
```

### Grafikler

```text
outputs/figures/confusion_matrix_isolation_forest.png
outputs/figures/confusion_matrix_autoencoder.png
outputs/figures/roc_curve_comparison.png
outputs/figures/precision_recall_curve_comparison.png
outputs/figures/score_distribution_autoencoder.png
outputs/figures/autoencoder_training_history.png
outputs/figures/autoencoder_threshold_sweep.png
```

## Bu V2 sürümünde eklenenler

- Train/test dosya dağılımı raporu
- Etiket dağılımı raporu
- Dosya bazlı satır sayısı raporu
- Saldırı türüne/etikete göre başarı analizi
- Dosya bazlı başarı analizi
- Precision-Recall eğrisi
- Autoencoder eğitim loss grafiği
- Autoencoder eşik hassasiyeti analizi
- Reconstruction error'a en çok katkı yapan özellikler
- Otomatik deney yorumu metni

## Sonuçların yorumlanması

DDoS tespitinde yalnızca accuracy değerine bakmak yeterli değildir. Özellikle şu metrikler önemlidir:

- **Recall:** Saldırı trafiğinin ne kadarını yakaladığını gösterir.
- **Precision:** Saldırı denilen örneklerin ne kadarının gerçekten saldırı olduğunu gösterir.
- **F1-score:** Precision ve recall dengesini gösterir.
- **ROC-AUC:** Skorların ayırt ediciliğini gösterir.
- **Average Precision / PR eğrisi:** Dengesiz veri setlerinde ROC-AUC'ye ek olarak önemlidir.

Genellikle DDoS tespitinde recall yüksek olmalıdır; çünkü saldırı trafiğini kaçırmak güvenlik açısından kritiktir.
