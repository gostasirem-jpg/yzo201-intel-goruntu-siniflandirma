# YZO 201 Dönem Sonu Projesi: Intel Görüntü Sınıflandırma

**Öğrenci:** İrem Göktaş
**Ders:** YZO 201 Yapay Sinir Ağları ve Derin Öğrenme

Bu proje, doğal sahne fotoğraflarını 6 sınıfa ayıran derin öğrenme modelleri eğitir.
Altı deney yapılmıştır: (1) baseline CNN, (2) Dropout, veri artırma ve erken durdurma, (3, 3b) ImageNet'te
önceden eğitilmiş ResNet18 ile transfer learning, (4a–4d) normalleştirme ve aktivasyon karşılaştırması,
(5) Flatten yerine global average pooling, (6a, 6b) etiketsiz görüntülerle öz-denetimli (self-supervised) öğrenme.

**En iyi sonuç:** ResNet18, test doğruluğu **%93,4**, macro F1 **0,935**.

## 1. Veri kümesi

- **Ad:** Intel Image Classification
- **Kaynak:** https://www.kaggle.com/datasets/puneet6060/intel-image-classification
- **Sınıflar (6):** buildings, forest, glacier, mountain, sea, street
- **Kullanılan kısım:** `seg_train` + `seg_test` (17.034 etiketli görüntü). Etiketsiz `seg_pred` klasörü (7.301 görüntü) yalnızca Deney 6'nın ön eğitiminde kullanılmıştır.
- Veri kümesi teslim dosyasına eklenmemiştir; yukarıdaki bağlantıdan erişilebilir.

## 2. Dosyalar

| Dosya | Açıklama |
|---|---|
| `YZO201_Intel_Proje.ipynb` | Tüm kod (veri analizi, eğitim, değerlendirme) |
| `README.md` | Bu dosya |
| `YZO201_Rapor_Irem_Goktas.pdf` | Proje raporu |
| `sonuclar_tum.csv` | Bütün deneylerin doğrulama ve test sonuçları |
| `gorseller/` | Notebook'un ürettiği grafikler |

Notebook çalıştırıldığında model ağırlıkları (`*.pth`) ve eğitim geçmişleri (`hist_*.json`) da üretilir;
boyutları nedeniyle buraya eklenmemiştir.

## 3. Çalışma ortamı ve paket sürümleri

Proje Kaggle Notebook üzerinde, **NVIDIA Tesla T4** GPU ile çalıştırılmıştır.

| Paket | Sürüm |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 |
| scikit-learn | 1.6.1 |
| NumPy | 2.1.3 |
| Pillow | 13.0.0 |
| Matplotlib | 3.10.0 |

Kendi bilgisayarınızda çalıştırmak için:

```bash
pip install torch==2.11.0 torchvision==0.26.0 scikit-learn==1.6.1 numpy==2.1.3 pillow==13.0.0 matplotlib==3.10.0 pandas imagehash opencv-python
```

## 4. Çalıştırma adımları

### Kaggle üzerinde (önerilen)
1. Kaggle'da notebook'u açın (**File → Import Notebook** ile `.ipynb` dosyasını yükleyin).
2. Sağ panelden **Add Input** ile *puneet6060/intel-image-classification* veri kümesini ekleyin.
3. **Settings → Accelerator → GPU T4 x2** seçin ve **Internet**'i açın (ResNet18 ağırlıkları ve `imagehash` paketi indirilir).
4. **Run All** ile tüm hücreleri sırayla çalıştırın. Toplam süre yaklaşık 2 saat 20 dakikadır.

### Kendi bilgisayarınızda
1. Veri kümesini Kaggle'dan indirip bir klasöre açın.
2. Notebook'taki `DATA_ROOT` değişkenini bu klasörün yolu olarak değiştirin
   (klasörün içinde `seg_train/seg_train`, `seg_test/seg_test` ve `seg_pred/seg_pred` bulunmalıdır).
3. Yukarıdaki paketleri kurun ve notebook'u Jupyter ile baştan sona çalıştırın.
   GPU yoksa kod CPU'da da çalışır, ancak eğitim çok daha uzun sürer.

## 5. Yeniden üretilebilirlik ayarları

- **Random seed:** 42 (`random`, `numpy`, `torch` için sabitlenmiştir)
- `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`
- **Veri bölme:** katmanlı (stratified) %70 / %15 / %15 → 11.902 / 2.550 / 2.551 görüntü
- **Veri temizliği:** MD5 ile 18 kopya grubu bulunmuş; etiketleri çelişen 13 gruptaki
  tüm görüntüler ve aynı etiketli 5 gruptaki fazla kopyalar silinmiştir (31 görüntü, kalan 17.003).
- **Benzer görüntü kontrolü:** pHash ile test kümesindeki 22 görüntünün (Hamming mesafesi ≤ 4) eğitimde
  neredeyse aynısı bulunmuştur; bunlar çıkarıldığında Deney 2'nin test doğruluğu %87,38'den %87,27'ye düşmüştür.
- **Gri, bulanık, karanlık görüntüler:** 833 gri, 19 bulanık (Laplacian varyansı < 100), 192 karanlık (ortalama parlaklık < 40)
  görüntü bulunmuş, silinmemiştir. Tüm test griye çevrildiğinde ResNet18'in doğruluğu %93,4'ten %90,4'e düşmüştür.
- Not: Son iki tam çalıştırmada Deney 1–3b birebir aynı sonucu vermiştir. Başka bir çalıştırmada ise sonuçlar 1–2 puana
  kadar farklı çıkmıştır; bu büyüklükteki farklar anlamlı sayılmamalıdır.

## 6. Temel ayarlar

| Ayar | Değer |
|---|---|
| Girdi boyutu | CNN: 3 × 150 × 150 · ResNet18: 3 × 224 × 224 |
| Normalleştirme | CNN: eğitim kümesinden hesaplanan ortalama (0,437, 0,459, 0,450) ve std (0,271, 0,269, 0,298) · ResNet18: ImageNet değerleri |
| CNN modeli | 4 bloklu CNN (Conv-ReLU-MaxPool ×4, Linear 10368→128→6), 1,43 M parametre |
| Transfer learning | ResNet18 (ImageNet ağırlıkları), son katman 6 çıkışlı Linear, tüm ağ ince ayar |
| Kayıp fonksiyonu | CrossEntropyLoss |
| Optimizer | Adam · lr: CNN 0,001, Deney 3 0,0001, Deney 3b 0,00001 |
| Batch size | 64 |
| Deney 1 (baseline) | Genelleme yöntemi yok, 15 epoch |
| Deney 2 | Dropout = 0,5; veri artırma (RandomResizedCrop %80–100, yatay çevirme p = 0,5); early stopping (patience = 6, en fazla 30 epoch) |
| Deney 3 / 3b | ResNet18, aynı veri artırma; early stopping (patience = 5, en fazla 20 epoch) |
| Deney 4a–4d | Deney 2 ayarları; girdi: /255, veri kümesi standardı veya görüntü başına standart; aktivasyon: ReLU veya LeakyReLU |
| Deney 5 | Deney 2 ayarları; Flatten yerine global average pooling (114.726 parametre) |
| Deney 6a / 6b | Deney 5 mimarisi; gövde 7.277 etiketsiz görüntüde dönme açısı tahminiyle ön eğitildi (15 epoch); 6a tüm ağ, 6b yalnızca son katmanlar eğitildi |
| Model seçimi | Her deneyde doğrulama kaybının en düşük olduğu epoch kaydedilmiş; son model doğrulama doğruluğuna göre seçilmiştir |

## 7. Sonuçlar

| Deney | En iyi / toplam epoch | Val acc | Val F1 | Test acc | Test F1 |
|---|---|---|---|---|---|
| Deney 1: Baseline CNN | 5 / 15 | %83,3 | 0,834 | %83,3 | 0,834 |
| Deney 2: Dropout + veri artırma + early stopping | 17 / 23 | %88,1 | 0,882 | %87,4 | 0,875 |
| **Deney 3: ResNet18, lr 1e-4 (son model)** | 3 / 8 | **%94,8** | **0,948** | **%93,4** | **0,935** |
| Deney 3b: ResNet18, lr 1e-5 | 11 / 16 | %94,4 | 0,945 | %93,2 | 0,934 |
| Deney 4a: /255 + ReLU | 29 / 30 | %87,7 | 0,878 | %87,6 | 0,877 |
| Deney 4b: /255 + LeakyReLU | 18 / 24 | %86,7 | 0,868 | %87,1 | 0,872 |
| Deney 4c: Standart + LeakyReLU | 10 / 16 | %87,0 | 0,870 | %86,6 | 0,867 |
| Deney 4d: Görüntü başına standart + ReLU | 17 / 23 | %87,2 | 0,873 | %86,2 | 0,863 |
| Deney 5: Global average pooling | 28 / 30 | %88,0 | 0,881 | %87,1 | 0,872 |
| Deney 6a: Öz-denetimli + tüm ağ ince ayar | 29 / 30 | %88,1 | 0,881 | %87,1 | 0,872 |
| Deney 6b: Öz-denetimli, gövde donuk | 27 / 30 | %73,3 | 0,733 | %71,2 | 0,713 |

Son model doğrulama doğruluğuna göre seçilmiştir; test sonuçları yalnızca raporlama içindir.
Son modelin hatalarının %70'i glacier–mountain ve buildings–street çiftlerinde toplanmıştır.
Ayrıntılı analiz için rapora bakınız.

## 8. Kaynaklar

- Veri kümesi: Bansal, P. *Intel Image Classification*, Kaggle.
  https://www.kaggle.com/datasets/puneet6060/intel-image-classification
- He, K. ve diğerleri (2016). Deep Residual Learning for Image Recognition. *CVPR 2016* (ResNet).
- Gidaris, S. ve diğerleri (2018). Unsupervised Representation Learning by Predicting Image Rotations. *ICLR 2018*.
- Lin, M. ve diğerleri (2014). Network In Network. *ICLR 2014* (global average pooling).
- PyTorch belgeleri: https://pytorch.org/docs/stable/
- ImageHash: https://github.com/JohannesBuchner/imagehash
- scikit-learn belgeleri: https://scikit-learn.org/stable/
- Karagöz, Y. E. (2026). YZO 201 Dönem Sonu Projesi notebook'u: kopya görüntü kontrolü fikri.
- Claude (Anthropic): kodun yazılması, kavramların açıklanması ve rapor taslağı için yapay zekâ asistanı olarak kullanılmıştır.
