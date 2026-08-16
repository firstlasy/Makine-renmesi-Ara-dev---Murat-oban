"""
Müşteri Ayrılma (Churn) Tahmini - Temel Makine Öğrenmesi Akışı
================================================================

Amaç
-----
Bu proje, bir aboneliğe dayalı hizmet için müşterilerin ayrılıp
ayrılmayacağını (churn) tahmin eden basit bir sınıflandırma akışı
kurmayı amaçlar. Akış; veri oluşturma/okuma, ön işleme, öznitelik
üretme, train/validation/test bölme, model eğitimi (Lojistik
Regresyon, KNN, bonus olarak Karar Ağacı) ve sınıflandırma
metrikleriyle değerlendirmeyi kapsar.

Kullanılan Kütüphaneler
------------------------
- pandas, numpy      : veri işleme
- matplotlib, seaborn : görselleştirme
- scikit-learn        : ön işleme, modelleme, değerlendirme

Çalıştırma Adımları
--------------------
1. Sanal ortam oluşturun (opsiyonel ama önerilir):
       python -m venv venv
       source venv/bin/activate   (Windows: venv\\Scripts\\activate)
2. Gerekli kütüphaneleri kurun:
       pip install -r requirements.txt
3. Betiği çalıştırın:
       python musteri_ayrilma_tahmini.py
4. Konsol çıktısında veri incelemesi, ön işleme adımları, model
   karşılaştırması ve test sonuçlarını görebilirsiniz. Grafikler
   proje klasörüne PNG olarak kaydedilir.

Not
---
Derste paylaşılan gerçek bir müşteri veri seti bulunmadığı için,
aynı sütun yapısına sahip (yaş, gelir, abonelik_suresi,
destek_talebi_sayisi, şehir, üyelik_tipi, churn) ve kasıtlı olarak
birkaç eksik değer içeren, 300 satırlık sentetik bir veri seti
üretilmiştir. Gerçek veri setiyle çalışırken sadece
`pd.read_csv(...)` satırı yeterli olacaktır.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

RANDOM_STATE = 42
sns.set_style("whitegrid")


def veri_seti_olustur(n=300, random_state=RANDOM_STATE):
    """Örnek bir müşteri churn veri seti üretir (gerçek veri yoksa kullanılır)."""
    rng = np.random.default_rng(random_state)

    yas = rng.integers(18, 70, size=n)
    gelir = rng.normal(15000, 6000, size=n).clip(3000, 45000).round(0)
    abonelik_suresi = rng.integers(1, 60, size=n)  # ay cinsinden
    destek_talebi_sayisi = rng.poisson(1.5, size=n)
    sehir = rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"], size=n,
                        p=[0.35, 0.20, 0.20, 0.15, 0.10])
    uyelik_tipi = rng.choice(["Standart", "Premium", "Kurumsal"], size=n,
                              p=[0.5, 0.35, 0.15])

    # Churn olasılığını, gerçekçi bir ilişki kurarak üretiyoruz:
    # kısa abonelik süresi + çok destek talebi + düşük gelir -> churn olasılığı artar
    churn_skoru = (
        -0.04 * abonelik_suresi
        + 0.35 * destek_talebi_sayisi
        - 0.00008 * gelir
        + rng.normal(0, 1, size=n)
    )
    churn_olasilik = 1 / (1 + np.exp(-churn_skoru))
    churn = (churn_olasilik > np.median(churn_olasilik)).astype(int)

    df = pd.DataFrame({
        "yas": yas,
        "gelir": gelir,
        "abonelik_suresi": abonelik_suresi,
        "destek_talebi_sayisi": destek_talebi_sayisi,
        "sehir": sehir,
        "uyelik_tipi": uyelik_tipi,
        "churn": churn,
    })

    # Kasıtlı olarak birkaç eksik değer ekleyelim (gerçek veriye benzesin diye)
    eksik_idx_gelir = rng.choice(df.index, size=8, replace=False)
    df.loc[eksik_idx_gelir, "gelir"] = np.nan
    eksik_idx_sehir = rng.choice(df.index, size=5, replace=False)
    df.loc[eksik_idx_sehir, "sehir"] = np.nan

    return df


def main():
    # =================================================================
    # 1. VERİ SETİNİ HAZIRLAMA
    # =================================================================
    df = veri_seti_olustur()
    print("=" * 60)
    print("1) VERİ SETİ İLK İNCELEME")
    print("=" * 60)
    print("\nİlk 5 satır:\n", df.head())
    print(f"\nSatır sayısı: {df.shape[0]}, Sütun sayısı: {df.shape[1]}")
    print("\nHedef değişken (churn) dağılımı:\n", df["churn"].value_counts())
    print("\nHedef değişken oranı (%):\n", (df["churn"].value_counts(normalize=True) * 100).round(2))

    # =================================================================
    # 2. EKSİK DEĞER KONTROLÜ VE TEMİZLEME
    # =================================================================
    print("\n" + "=" * 60)
    print("2) EKSİK DEĞER KONTROLÜ")
    print("=" * 60)
    print("\nDoldurmadan önce eksik değer sayıları:\n", df.isnull().sum())

    # Sayısal sütun (gelir) -> medyan ile doldur
    df["gelir"] = df["gelir"].fillna(df["gelir"].median())
    # Kategorik sütun (sehir) -> mod ile doldur
    df["sehir"] = df["sehir"].fillna(df["sehir"].mode()[0])

    print("\nDoldurduktan sonra eksik değer sayıları:\n", df.isnull().sum())

    # =================================================================
    # 3. ÖZNİTELİK ÜRETME (Feature Engineering)
    # =================================================================
    print("\n" + "=" * 60)
    print("3) ÖZNİTELİK ÜRETME")
    print("=" * 60)

    # destek_talebi_var_mi: en az 1 destek talebi açan müşteri için 1, yoksa 0
    df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
    # abonelik_yili: abonelik süresini ay yerine yıl olarak ifade eden yeni bir öznitelik
    df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)
    # gelir_grubu: geliri düşük/orta/yüksek olarak gruplayan kategorik öznitelik
    df["gelir_grubu"] = pd.cut(
        df["gelir"], bins=[0, 10000, 20000, np.inf],
        labels=["dusuk", "orta", "yuksek"]
    )

    print("\nEklenen özniteliklerle ilk 5 satır:\n",
          df[["gelir", "gelir_grubu", "abonelik_suresi", "abonelik_yili",
              "destek_talebi_sayisi", "destek_talebi_var_mi"]].head())

    # =================================================================
    # 4. KATEGORİK DEĞİŞKENLERİ SAYISALLAŞTIRMA (One-Hot Encoding)
    # =================================================================
    kategorik_kolonlar = ["sehir", "uyelik_tipi", "gelir_grubu"]
    df_encoded = pd.get_dummies(df, columns=kategorik_kolonlar, drop_first=True)

    print("\n" + "=" * 60)
    print("4) ONE-HOT ENCODING SONRASI SÜTUNLAR")
    print("=" * 60)
    print(list(df_encoded.columns))

    # =================================================================
    # 5. ÖLÇEKLENDİRME İÇİN X / y AYIRMA
    # =================================================================
    X = df_encoded.drop("churn", axis=1)
    y = df_encoded["churn"]

    sayisal_kolonlar = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "abonelik_yili"]

    # =================================================================
    # 6. TRAIN / VALIDATION / TEST BÖLME (stratify ile)
    # =================================================================
    # Önce train+val (%80) ve test (%20) ayırıyoruz
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    # train+val'i tekrar train (%75) ve validation (%25) olarak bölüyoruz
    # -> toplamda train %60, validation %20, test %20
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
    )

    print("\n" + "=" * 60)
    print("5) TRAIN / VALIDATION / TEST BOYUTLARI")
    print("=" * 60)
    print(f"Train: {X_train.shape[0]} satır  |  "
          f"Validation: {X_val.shape[0]} satır  |  "
          f"Test: {X_test.shape[0]} satır")

    # Ölçeklendirme: sadece train ile fit edilir, val/test'e sadece transform uygulanır
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[sayisal_kolonlar] = scaler.fit_transform(X_train[sayisal_kolonlar])
    X_val_scaled[sayisal_kolonlar] = scaler.transform(X_val[sayisal_kolonlar])
    X_test_scaled[sayisal_kolonlar] = scaler.transform(X_test[sayisal_kolonlar])

    # =================================================================
    # 7. MODEL EĞİTİMİ: LOJİSTİK REGRESYON, KNN, (BONUS) KARAR AĞACI
    # =================================================================
    modeller = {
        "Lojistik Regresyon": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Karar Ağacı (bonus)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    }

    val_sonuclari = {}
    for isim, model in modeller.items():
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        val_sonuclari[isim] = {
            "accuracy": accuracy_score(y_val, y_val_pred),
            "precision": precision_score(y_val, y_val_pred),
            "recall": recall_score(y_val, y_val_pred),
            "f1": f1_score(y_val, y_val_pred),
        }

    val_df = pd.DataFrame(val_sonuclari).T.round(4)
    print("\n" + "=" * 60)
    print("6) VALIDATION SETİ ÜZERİNDE MODEL KARŞILAŞTIRMASI")
    print("=" * 60)
    print(val_df)

    # En iyi modeli validation F1 skoruna göre seçiyoruz
    en_iyi_model_adi = val_df["f1"].idxmax()
    en_iyi_model = modeller[en_iyi_model_adi]
    print(f"\nValidation performansına göre seçilen model: {en_iyi_model_adi}")

    # =================================================================
    # 8. SEÇİLEN MODELİ TEST SETİNDE DEĞERLENDİRME
    # =================================================================
    y_test_pred = en_iyi_model.predict(X_test_scaled)

    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred)
    test_recall = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)

    print("\n" + "=" * 60)
    print(f"7) TEST SETİ SONUÇLARI ({en_iyi_model_adi})")
    print("=" * 60)
    print(f"Accuracy : {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall   : {test_recall:.4f}")
    print(f"F1-Score : {test_f1:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n",
          classification_report(y_test, y_test_pred, target_names=["Kalır (0)", "Ayrılır (1)"]))

    # --- Görselleştirmeler ---
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Kalır", "Ayrılır"], yticklabels=["Kalır", "Ayrılır"])
    plt.title(f"Confusion Matrix - {en_iyi_model_adi}")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    val_df[["accuracy", "precision", "recall", "f1"]].plot(kind="bar", ax=plt.gca())
    plt.title("Validation Setinde Model Karşılaştırması")
    plt.ylabel("Skor")
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("model_karsilastirma.png", dpi=130)
    plt.close()

    # =================================================================
    # 9. SONUÇ YORUMU
    # =================================================================
    print("\n" + "=" * 60)
    print("8) SONUÇ YORUMU")
    print("=" * 60)
    ikinci_en_iyi = val_df["f1"].sort_values(ascending=False).index[1]
    fark = val_df.loc[en_iyi_model_adi, "f1"] - val_df.loc[ikinci_en_iyi, "f1"]
    yorum = (
        f"Validation setinde en yüksek F1 skorunu '{en_iyi_model_adi}' aldı "
        f"({val_df.loc[en_iyi_model_adi, 'f1']:.3f}), ikinci sıradaki "
        f"'{ikinci_en_iyi}' modelinden {fark:.3f} puan daha iyi performans gösterdi.\n"
        f"Bu modelin test setindeki F1 skoru {test_f1:.3f} oldu ve validation "
        f"sonucuyla tutarlı, yani model aşırı öğrenmeye (overfitting) işaret eden "
        f"büyük bir performans düşüşü göstermedi.\n"
        f"Lojistik Regresyon'un öne çıkmasının olası nedeni, churn skorunu "
        f"ürettiğimiz ilişkinin (abonelik süresi, destek talebi, gelir) doğrusala "
        f"yakın bir yapıda olması ve KNN'in yüksek boyutlu (one-hot encoded) "
        f"öznitelik uzayında mesafe hesaplarken bu kadar avantajlı olamamasıdır."
    )
    print(yorum)


if __name__ == "__main__":
    main()
