# Kornea Hücre Sayıcı / Corneal Cell Counter

[Türkçe](#türkçe) | [English](#english)

---

## Türkçe

### Kornea Endotel Hücre Sayıcı + Deep Learning

Kornea endotel hücrelerini otomatik olarak tespit eden ve sayan bir görüntü işleme uygulaması. Cellpose (Deep Learning) ve klasik görüntü işleme algoritmalarını destekler.

### Özellikler

- **3 Farklı Algoritma:**
  - **Sınır (Canny Edge):** Klasik kenar tespiti
  - **Petek:** Adaptif eşikleme ile bal peteği yapısı tespiti
  - **Cellpose:** Deep Learning tabanlı hücre segmentasyonu (En iyi sonuç)

- **Gerçek Zamanlı Ayarlama:** Trackbar'lar ile parametreleri anlık değiştirin
- **Otomatik Optimizasyon:** En iyi parametreleri otomatik bul
- **Apple Silicon Desteği:** M1/M2/M3 Mac GPU hızlandırma (MPS)
- **Detaylı Analiz Raporu:** Hücre boyut dağılımı ve istatistikler

### Kurulum

```bash
# Sanal ortam oluştur
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Bağımlılıkları kur
pip install opencv-python numpy cellpose torch
```

### Kullanım

```bash
python hucre_say.py
```

1. **Alan Seçimi:** Fare ile dikdörtgen çizin, ENTER'a basın
2. **Algoritma Seçimi:** Trackbar ile 0/1/2 seçin
3. **Parametre Ayarı:** Slider'ları kullanın

### Kısayol Tuşları

| Tuş | İşlev |
|-----|-------|
| `O` | Otomatik optimizasyon |
| `S` | Sonucu kaydet |
| `R` | Yeni alan seç |
| `Q` | Çıkış |

### Cellpose Parametreleri

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `diameter` | 30 | Tahmini hücre çapı (piksel) |
| `min_size` | 50 | Minimum hücre alanı |
| `cellprob_threshold` | -3.0 | Düşük = daha fazla hücre |
| `flow_threshold` | 0.8 | Yüksek = daha toleranslı |
| `max_size_fraction` | 1.0 | Büyük hücreleri dahil et |

### Örnek Çıktı

```
==================================================
CELLPOSE ANALIZ RAPORU
==================================================
Cellpose tespit etti: 188 hücre
Alan istatistikleri:
  - Min alan: 50 px
  - Max alan: 814 px
  - Ortalama: 266 px
==================================================
```

---

## English

### Corneal Endothelial Cell Counter + Deep Learning

An image processing application that automatically detects and counts corneal endothelial cells. Supports Cellpose (Deep Learning) and classical image processing algorithms.

### Features

- **3 Different Algorithms:**
  - **Edge (Canny):** Classical edge detection
  - **Honeycomb:** Adaptive thresholding for honeycomb structure
  - **Cellpose:** Deep Learning based cell segmentation (Best results)

- **Real-time Adjustment:** Modify parameters instantly with trackbars
- **Auto Optimization:** Automatically find the best parameters
- **Apple Silicon Support:** M1/M2/M3 Mac GPU acceleration (MPS)
- **Detailed Analysis Report:** Cell size distribution and statistics

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install opencv-python numpy cellpose torch
```

### Usage

```bash
python hucre_say.py
```

1. **Select Region:** Draw a rectangle with mouse, press ENTER
2. **Choose Algorithm:** Use trackbar to select 0/1/2
3. **Adjust Parameters:** Use sliders

### Keyboard Shortcuts

| Key | Function |
|-----|----------|
| `O` | Auto optimization |
| `S` | Save result |
| `R` | Select new region |
| `Q` | Quit |

### Cellpose Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `diameter` | 30 | Estimated cell diameter (pixels) |
| `min_size` | 50 | Minimum cell area |
| `cellprob_threshold` | -3.0 | Lower = more cells |
| `flow_threshold` | 0.8 | Higher = more tolerant |
| `max_size_fraction` | 1.0 | Include large cells |

### Sample Output

```
==================================================
CELLPOSE ANALYSIS REPORT
==================================================
Cellpose detected: 188 cells
Area statistics:
  - Min area: 50 px
  - Max area: 814 px
  - Average: 266 px
==================================================
```

---

## License / Lisans

MIT License

## Acknowledgments / Teşekkürler

- [Cellpose](https://github.com/MouseLand/cellpose) - Deep Learning cell segmentation
- [OpenCV](https://opencv.org/) - Computer vision library
