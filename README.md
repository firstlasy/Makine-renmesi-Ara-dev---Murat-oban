# Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Ara Ödevi

## Projenin Amacı

Bu proje, bir aboneliğe dayalı hizmette müşterilerin ayrılıp ayrılmayacağını
(churn) tahmin eden, uçtan uca temel bir makine öğrenmesi akışı kurmayı
amaçlar. Akış; veri oluşturma, eksik değer temizliği, öznitelik üretme,
kategorik değişkenlerin sayısallaştırılması, ölçeklendirme, train/validation/
test bölme, model eğitimi (Lojistik Regresyon, KNN, bonus olarak Karar
Ağacı) ve sınıflandırma metrikleriyle değerlendirme adımlarını kapsar.

## Veri Seti

Derste paylaşılan gerçek bir müşteri veri seti bulunmadığı için, aynı sütun
yapısına sahip **300 satırlık sentetik bir veri seti** Python içinde
üretilmiştir (`veri_seti_olustur()` fonksiyonu). Sütunlar:

| Sütun | Açıklama |
|---|---|
| `yas` | Müşterinin yaşı |
| `gelir` | Aylık gelir (TL) |
| `abonelik_suresi` | Abonelik süresi (ay) |
| `destek_talebi_sayisi` | Açılan destek talebi sayısı |
| `sehir` | Müşterinin yaşadığı şehir |
| `uyelik_tipi` | Standart / Premium / Kurumsal |
| `churn` | Hedef değişken — 0 = kalır, 1 = ayrılır |

Veriye kasıtlı olarak birkaç eksik değer eklenmiştir (`gelir`: 8, `sehir`: 5)
ki eksik veri işleme adımı gerçekçi bir senaryoda uygulanabilsin.

> Gerçek bir veri setiyle çalışmak için `musteri_ayrilma_tahmini.py`
> içindeki `veri_seti_olustur()` çağrısını `pd.read_csv("dosya.csv")` ile
> değiştirmeniz yeterlidir; geri kalan akış sütun isimleri uyduğu sürece
> değişmeden çalışır.

## Nasıl Çalıştırılır

```bash
# 1. (Opsiyonel) Sanal ortam oluşturun
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 3. Betiği çalıştırın
python musteri_ayrilma_tahmini.py
```

Çalıştırıldığında konsola veri incelemesi, ön işleme adımları, model
karşılaştırması ve test sonuçları yazdırılır; `confusion_matrix.png` ve
`model_karsilastirma.png` grafikleri proje klasörüne kaydedilir.

## Uygulanan Adımlar

1. Veri seti oluşturma / yükleme
2. İlk inceleme (satır-sütun sayısı, hedef değişken dağılımı)
3. Eksik değer kontrolü ve doldurma (sayısal → medyan, kategorik → mod)
4. Öznitelik üretme: `destek_talebi_var_mi`, `abonelik_yili`, `gelir_grubu`
5. One-Hot Encoding (`sehir`, `uyelik_tipi`, `gelir_grubu`)
6. Train (%60) / Validation (%20) / Test (%20) bölme — `stratify` ile
7. Ölçeklendirme (yalnızca train ile `fit`, val/test'e `transform`)
8. Model eğitimi: Lojistik Regresyon, KNN (k=5), Karar Ağacı (bonus)
9. Validation performansına göre en iyi modelin seçilmesi
10. Seçilen modelin test setinde değerlendirilmesi

## Sonuçlar

### Validation Seti — Model Karşılaştırması

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **Lojistik Regresyon** | 0.750 | 0.714 | **0.833** | **0.769** |
| KNN (k=5) | 0.667 | 0.656 | 0.700 | 0.677 |
| Karar Ağacı (bonus) | 0.750 | **0.895** | 0.567 | 0.694 |

### Test Seti — Seçilen Model: Lojistik Regresyon

| Metrik | Değer |
|---|---|
| Accuracy | 0.783 |
| Precision | 0.793 |
| Recall | 0.767 |
| F1-Score | 0.780 |

Confusion Matrix:

```
              Tahmin: Kalır   Tahmin: Ayrılır
Gerçek: Kalır       24               6
Gerçek: Ayrılır      7              23
```

## Sonuç Yorumu

Validation setinde en yüksek F1 skorunu **Lojistik Regresyon** aldı (0.769),
ikinci sıradaki Karar Ağacı modelinden 0.075 puan daha iyi performans
gösterdi. Bu modelin test setindeki F1 skoru 0.780 oldu ve validation
sonucuyla tutarlı çıktı — yani modelde aşırı öğrenmeye (overfitting) işaret
eden belirgin bir performans düşüşü gözlenmedi.

Lojistik Regresyon'un öne çıkmasının olası nedeni, veri setindeki churn
ilişkisinin (abonelik süresi, destek talebi sayısı, gelir ile) büyük ölçüde
doğrusala yakın bir yapıda kurulmuş olmasıdır. KNN ise one-hot encoding
sonrası oluşan yüksek boyutlu öznitelik uzayında mesafe hesaplarken bu kadar
avantajlı olamadı. Karar Ağacı, precision açısından en iyi sonucu verse de
(0.895) recall değeri düşük kaldı (0.567) — yani gerçekten ayrılacak
müşterilerin önemli bir kısmını kaçırdı, bu da churn tahmininde istenmeyen
bir durumdur.

## Proje Yapısı

```
.
├── musteri_ayrilma_tahmini.py   # Ana kod
├── requirements.txt              # Gerekli kütüphaneler
├── README.md                     # Bu dosya
├── confusion_matrix.png          # Çalıştırınca üretilir
└── model_karsilastirma.png       # Çalıştırınca üretilir
```
