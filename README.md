---
title: Yazıdan Sese
emoji: 🎤
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.13"
app_file: main.py
pinned: false
---
# Yazıdan Sese

[![Yazıdan Sese](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/tekrei/yazidansese)

Türkçe metinleri yüksek kaliteli ses kayıtlarına dönüştüren web uygulaması.

Üç ücretsiz motordan biri seçilebilir. MMS ve Pocket TTS yerelde, Edge TTS çevrim içi çalışır:

| Motor | Sesler | Model lisansı |
| --- | --- | --- |
| [MMS](https://huggingface.co/facebook/mms-tts-tur) (varsayılan) | 1 | CC-BY-NC 4.0, ticari kullanım yasak |
| [Edge TTS](https://github.com/rany2/edge-tts) | Emel, Ahmet; hız ayarlı | Microsoft'un çevrim içi servisi, resmî API değil |
| [Pocket TTS Turkish](https://huggingface.co/wite-tech/pocket-tts-turkish) | 3 kadın, 3 erkek | CC-BY 4.0, kaynak belirtilmeli |

Edge TTS seçildiğinde metin Microsoft'a gönderilir; gizli belgeler için yerel motorları kullanın. Servis haber
vermeden değişebilir veya kapanabilir.

## Özellikler

- **Türkçe Desteği:** `facebook/mms-tts-tur` modeli ile optimize edilmiş doğal ses sentezi.
- **Dosya Desteği:** PDF, DOCX, EPUB, TXT ve Markdown (en fazla 20 MB, karakter sınırı yok).
- **Bölüm Bölüm MP3:** Her bölüm ayrı dosya olur ve biter bitmez indirilebilir; sonunda tümü ZIP olarak alınabilir.
- **Kaldığı Yerden Devam:** Yarıda kalan işte, aynı dosya ve ayarlarla yeniden başlatınca biten bölümler tekrar üretilmez.
- **Uzun Metin İşleme:** Metni anlamlı parçalara (chunk) bölerek prosodiyi korur ve bellek hatalarını önler.
- **Deterministik Çıktı:** Seed (tohum) değeri ile aynı metinden her zaman aynı sesin üretilmesini sağlar.
- **Hızlı Kurulum:** `uv` ile saniyeler içinde çalışma ortamı hazırlama.
- **Web Arayüzü:** Gradio tabanlı kullanıcı dostu arayüz.

## Bölümler nasıl belirlenir?

| Dosya | Kaynak |
| --- | --- |
| DOCX | Başlık 1 / Başlık 2 stilleri |
| PDF | Yer imleri (içindekiler) |
| EPUB | Kitabın kendi bölüm dosyaları |
| TXT, MD | `#` / `##` başlıkları, "BÖLÜM 1", "Birinci Bölüm", "Önsöz" gibi satırlar |

"Süreye göre" seçilirse bölüm sınırları yerine seçtiğiniz uzunluk (1-60 dakika) kullanılır; her MP3 bir cümle
sonunda biter. PDF'lerde sayfa numaraları, üst/alt bilgiler ve ana metinden küçük puntolu dipnotlar ayıklanır.

Biten MP3'ler tek tek, ZIP olarak veya tek bir MP3'te birleştirilmiş halde indirilebilir.

Başlık bulunamazsa veya bir bölüm 20.000 karakterden uzunsa metin paragraf ve cümle sınırlarından bölünür.
Taranmış (resim) PDF'ler desteklenmez.

MP3 dosyaları `cache/jobs` altında tutulur. Toplam boyut 1000 MB'ı geçince en eski işler silinir. Hugging Face
Space yeniden başlatıldığında bu dosyalar kaybolabilir.

## Kurulum

Uygulamayı çalıştırmanın en kolay yolu **uv** kullanmaktır. Bu araç, gerekli olan Python sürümünü ve kütüphaneleri sizin yerinize otomatik olarak ayarlar.

### 1. Adım: uv Paket Yöneticisini Kurun
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 2. Adım: Uygulamayı İndirin
Bu projeyi ZIP olarak indirin ve bir klasöre çıkartın. Terminali (veya Komut İstemi'ni) bu klasörün içinde açın.

---

## Kullanım

### Uygulamayı Başlatma

Terminalde şu komutu yazmanız yeterlidir:
```bash
uv run python main.py
```

### Seçenekler

| Parametre | Açıklama | Varsayılan |
| --- | --- | --- |
| `--port` | Web arayüzü portu | `7860` |
| `--share` | Gradio paylaşım linki oluşturur | `False` |

### Geliştirme

#### Geliştirme ortamını kurma

Geliştirme bağımlılıklarını (Ruff linter vb.) yüklemek için:
```bash
uv sync --all-groups
```

#### Hot reload ile çalıştırma

```bash
uv run gradio main.py
```

#### Kod kontrol etme (linting)

```bash
uv run ruff check app main.py
uv run ruff format app main.py
```

### Testler

```bash
uv run pytest                                    # tüm testler
uv run pytest tests/test_long_documents.py       # tek dosya
uv run pytest -k edge                            # adında "edge" geçenler
```

Testler için `ffmpeg` kurulu olmalıdır. Ses modelleri indirilmez ve internet servisleri çağrılmaz; motorlar
testlerde taklit edilir.

## Proje Yapısı

```text
├── main.py               # Giriş noktası
├── pyproject.toml
└── README.md
```

## Bağımlılıklar

### Üretim Bağımlılıkları

| Paket | Görev |
| --- | --- |
| `transformers` | MMS modeli |
| `pocket-tts-turkish` | Pocket TTS motoru |
| `edge-tts` | Edge TTS motoru |
| `torch` | Derin öğrenme arka ucu |
| `nltk` | Metin işleme ve cümle bölme |
| `gradio` | Web arayüzü |
| `pydub` | ffmpeg yolunu bulma |
| `pypdf` | PDF dosyalarından metin çıkarma |
| `python-docx` | DOCX (Word) dosyalarından metin çıkarma |
| `tenacity` | Retry mekanizması |
| `num2words` | Sayıdan kelimeye dönüştürme |

### Geliştirme Bağımlılıkları

| Paket | Görev |
| --- | --- |
| `ruff` | Python linter ve formatter |
| `pre-commit` | Git hook yönetimi |

## HuggingFace Space Deployment

Öncelikle space deposu ek remote olarak eklenmeli:

    git remote add space https://huggingface.co/spaces/tekrei/yazidansese

Daha sonra yeni sürümler de oraya itilebilir:

    git push --force space main

İtmeden önce bağımlılıklar yenilenmelidir:

```bash
./generate_requirements.sh
```

Bu komut `requirements.txt` dosyasını `uv.lock` ve `pyproject.toml` ile senkronize eder.

Not: Bazı Hugging Face TTS modelleri tokenizer backend'i olarak `sentencepiece` ve `tiktoken` gerektirebilir. Bu paketler Space kurulumunda dahil edilmelidir; aksi halde model yükleme sırasında tokenizer hatası alınabilir.

Yapılandırma bilgileri için: <https://huggingface.co/docs/hub/spaces-config-reference>

`sdk_version`, [requirements.txt](./requirements.txt) içindeki Gradio sürümüne eşit olmalıdır.

İşlem başarılı olursa uygulamaya şuradan erişilebilir: <https://huggingface.co/spaces/tekrei/yazidansese>