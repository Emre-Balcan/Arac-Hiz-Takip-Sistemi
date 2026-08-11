# Araç Takip ve Hız Tahmin Sistemi

Bu proje, bir trafik videosundaki araçları **YOLO** ile algılar, **ByteTrack** ile takip eder ve iki ölçüm çizgisi arasındaki geçiş süresini kullanarak yaklaşık araç hızını hesaplar.

Proje iki yönlü yollarda çalışacak şekilde hazırlanmıştır:

- Sol ve sağ yol ayrı ayrı değerlendirilir.
- Araçlara takip kimliği (`ID`) verilir.
- Hızlar `km/h` cinsinden görüntülenir.
- 130 km/h ve üzerindeki araçlar kırmızı renkle `HIZ IHLALI` olarak işaretlenir.
- İşlenen video `output/gemini_sonuc.mp4` olarak kaydedilir.

> Bu proje eğitim ve trafik analizi amaçlı yaklaşık hız tahmini yapar. Radar/LIDAR veya kalibre edilmiş ve sertifikalı bir hız denetleme cihazının yerine geçmez.

## Kullanılan teknolojiler

- Python 3.11
- Ultralytics YOLO11
- ByteTrack
- OpenCV
- NumPy

## Proje klasör yapısı

```text
arac-hiz-takip/
├── input/
│   └── GeminiTrafic_Video.mp4
├── output/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

`input` ve `output` klasörlerindeki video dosyaları büyük olabileceği için GitHub'a yüklenmez. Test videosunu projeyi çalıştıracak kişi kendisi `input` klasörüne koymalıdır.

## Windows kurulumu

### 1. Projeyi indirin

```bat
git clone GITHUB_PROJE_ADRESINIZ
cd arac-hiz-takip
```

`GITHUB_PROJE_ADRESINIZ` bölümünü kendi GitHub depo adresinizle değiştirin.

### 2. Sanal ortam oluşturun

```bat
python -m venv venv
```

### 3. Sanal ortamı etkinleştirin

Windows CMD için:

```bat
venv\Scripts\activate
```

Komut satırının başında `(venv)` görünmelidir.

### 4. Gerekli paketleri yükleyin

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Video klasörlerini oluşturun

```bat
mkdir input
mkdir output
```

Klasörler zaten varsa CMD bir uyarı gösterebilir; bu bir sorun değildir.

### 6. Test videosunu yerleştirin

Kullanılacak videoyu aşağıdaki isimle `input` klasörüne koyun:

```text
input/GeminiTrafic_Video.mp4
```

Başka isimde bir video kullanılacaksa `main.py` içindeki şu ayarı değiştirin:

```python
INPUT_VIDEO = "input/GeminiTrafic_Video.mp4"
```

## Projeyi çalıştırma

Her yeni CMD açıldığında önce sanal ortamı etkinleştirin:

```bat
venv\Scripts\activate
```

Ardından projeyi çalıştırın:

```bat
python main.py
```

Sanal ortamı etkinleştirmeden doğrudan çalıştırmak için:

```bat
venv\Scripts\python.exe main.py
```

İlk çalıştırmada YOLO model dosyası otomatik olarak indirilebilir.

## Sonuç videosu

İşlem tamamlandığında sonuç şuraya kaydedilir:

```text
output/gemini_sonuc.mp4
```

Windows CMD üzerinden açmak için:

```bat
start output\gemini_sonuc.mp4
```

Önizleme penceresini `Q` tuşuyla kapatabilirsiniz. Pencere kapansa bile video arka planda işlenmeye ve kaydedilmeye devam eder.

## Önemli ayarlar

Temel ayarlar `main.py` dosyasının üst kısmındadır:

```python
LEFT_SPEED_FACTOR = 0.50
RIGHT_INNER_LANE_SPEED_FACTOR = 0.45
RIGHT_OTHER_LANES_SPEED_FACTOR = 0.55
SPEED_LIMIT_KMH = 130.0
```

Yol ölçüleri:

```python
ROAD_WIDTH_METERS = 20.0
ROAD_LENGTH_METERS = 100.0
```

Bu değerler mevcut test videosuna göre kalibre edilmiştir. Farklı kamera veya video kullanıldığında şunların yeniden ayarlanması gerekir:

- Yol köşe koordinatları
- Ölçüm çizgilerinin konumları
- Yolun gerçek genişliği ve uzunluğu
- Sol ve sağ şerit hız katsayıları

## Performans

Proje varsayılan olarak CPU üzerinde çalışan küçük ve hızlı YOLO modelini kullanır:

```python
MODEL_NAME = "yolo11n.pt"
MODEL_IMAGE_SIZE = 640
```

İşleme penceresinin yavaş ilerlemesi kaynak videonun FPS değerini değiştirmez. Kaydedilen sonuç videosu kaynak videonun gerçek FPS değeriyle oluşturulur.

## Sık karşılaşılan hata

### `ModuleNotFoundError: No module named 'ultralytics'`

Sanal ortamı etkinleştirin:

```bat
venv\Scripts\activate
```

Ardından paketleri yükleyin:

```bat
pip install -r requirements.txt
```

## Projeyi GitHub'a yükleme

GitHub'da boş bir repository oluşturduktan sonra proje klasöründe aşağıdaki komutları çalıştırın:

```bat
git init
git add .
git commit -m "Araç takip ve hız tahmin sistemi eklendi"
git branch -M main
git remote add origin GITHUB_REPOSITORY_ADRESINIZ
git push -u origin main
```

Örnek repository adresi:

```text
https://github.com/kullanici-adiniz/arac-hiz-takip.git
```

Git daha önce kullanıcı bilgilerinizi istemişse bir kez şu ayarları yapın:

```bat
git config --global user.name "GitHub kullanıcı adınız"
git config --global user.email "GitHub e-posta adresiniz"
```

## Not

Gerçek bir kamera sisteminde doğru hız ölçümü için yol üzerindeki referans noktalarının fiziksel mesafesi ölçülmeli ve kamera sabit olmalıdır. Kamera konumu değiştiğinde perspektif ve hız kalibrasyonu yeniden yapılmalıdır.
