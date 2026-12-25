# Astro Image Processor

Astronomik `.fit` / `.fits` görüntülerini Ubuntu (WSL ve veri merkezi sunucusu) ortamında `astropy`, `ccdproc`, `numpy`, `scipy`, `sep`, `photutils` ve yerel `astrometry.net` (`solve-field`) ile işlemek için tasarlanmış taşınabilir Python projesi.

## Proje Yapısı

```text
astro_image_processor/
├── config.yaml                 # Varsayılan proje, astrometry ve grafik ayarları
├── .env.example                # Sunucuya özel yol ayarları için şablon
├── .gitignore                  # Büyük FITS/index dosyaları, .venv ve .env Git dışı bırakılır
├── pyproject.toml              # Test (pytest) yapılandırması
├── requirements.txt            # Python bağımlılıkları
├── data/
│   ├── raw/                    # Ham astronomik FITS görüntüleri
│   ├── calibrated/             # Bias/Dark/Flat kalibrasyonlu görüntüler
│   └── processed/              # Son işlenmiş çıktılar
├── src/
│   └── astro_processor/
│       ├── __init__.py
│       └── config.py           # config.yaml + .env okuyucu (sabit yol yok)
└── tests/
    └── test_config.py          # Yapılandırma testleri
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
