# Astro Image Processor

Astronomik `.fit` / `.fits` görüntülerini Ubuntu (WSL ve veri merkezi sunucusu) ortamında `astropy`, `ccdproc`, `numpy`, `scipy`, `sep`, `photutils` ve yerel `astrometry.net` (`solve-field`) ile işlemek için tasarlanmış taşınabilir Python projesi.

> Bu proje **Gemini** ve **Antigravity** yardımıyla geliştirilmektedir.

## Proje Yapısı

```text
astro_image_processor/
├── LICENSE                     # MIT Lisansı
├── config.yaml                 # Varsayılan proje, astrometry ve grafik ayarları
├── .env.example                # Sunucuya özel yol ayarları için şablon
├── .gitignore                  # Büyük FITS/index dosyaları, .venv ve .env Git dışı bırakılır
├── pyproject.toml              # Test (pytest) yapılandırması
├── requirements.txt            # Python bağımlılıkları
├── data/
│   ├── raw/                    # Ham astronomik FITS görüntüleri
│   ├── calibration/            # Ham Bias / Dark / Flat kalibrasyon kareleri
│   ├── calibrated/             # Kalibre edilmiş görüntüler ve masters/ klasörü
│   ├── catalogs/               # Katalog, efemeris ve yaklaşım (.xlsx/.txt/.csv) dosyaları
│   └── processed/              # Son işlenmiş çıktılar (detections/, previews/, wcs/, tracks/)
├── src/
│   └── astro_processor/
│       ├── __init__.py
│       ├── config.py           # config.yaml + .env okuyucu (sabit yol yok)
│       ├── fits_io.py          # FITS okuma, header özeti, jd_mid, rakım ve takip ipucu
│       ├── calibration.py      # ccdproc tabanlı opsiyonel Bias/Dark/Flat kalibrasyonu
│       ├── detector.py         # SEP arka plan, kaynak tespiti, AUTO mod ve CSV/JSON çıktı
│       ├── streak_detector.py  # NT kareleri için yönlü eşleşmeli filtre ve kenar korumalı yıldız izi tespiti
│       ├── preview.py          # Matplotlib (Agg) başsız tespit ve takip/O-C PNG önizleme üretici
│       ├── wcs_solver.py       # Yerel astrometry.net (solve-field) WCS çözücü, .corr ve RA/Dec eşleme
│       ├── tracker.py          # NT öncelikli 3 katmanlı yıldız eleme, kinematik takip ve POD çıktısı
│       └── catalog_matcher.py  # Çift modlu efemeris interpolasyonu ve TKS_Conj_*.xlsx eşleştiricisi
└── tests/
    ├── test_config.py          # Yapılandırma testleri
    ├── test_fits_io.py         # FITS okuma ve header testleri
    ├── test_calibration.py     # Bias/Dark/Flat kalibrasyon ve fallback testleri
    ├── test_detector.py        # Tespit, AUTO takip ve önizleme testleri
    ├── test_streak_detector.py # Yönlü eşleşmeli filtre ve kenar koruması testleri
    ├── test_wcs_solver.py      # Yerel WCS çözücü, XYLS ve RA/Dec dönüşüm testleri
    ├── test_tracker.py         # Çoklu kare takip, yıldız eleme, RA 0°/360° ve gap testleri
    └── test_catalog_matcher.py # Efemeris interpolasyonu, TIMESYS ve TKS_Conj eşleştirme testleri
```

## Kurulum (Ubuntu / WSL)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Başka Bir Sunucuya Taşıma

Projedeki kodlar hiçbir dosya yolunu sabit (hardcoded) tutmaz. Veri merkezindeki Ubuntu sunucuda veriler ve yerel `astrometry.net` index dosyaları farklı dizinlerde duruyorsa sadece `.env.example` dosyasını `.env` olarak kopyalayıp ilgili yolları yazmanız yeterlidir:

```bash
cp .env.example .env
# Örnek .env ayarları:
# ASTRO_DATA_DIR=/mnt/astro_storage/data
# ASTROMETRY_INDEX_DIR=/usr/share/astrometry
# MPLBACKEND=Agg
```

## Testleri Çalıştırma

```bash
source .venv/bin/activate
pytest
```

## Lisans

Bu proje **MIT Lisansı** ile lisanslanmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakabilirsiniz.
