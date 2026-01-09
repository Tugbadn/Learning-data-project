Sentiment Analysis Project
--------------------------
Bu proje Google Play Store yorumlarını analiz ederek duygu sınıflandırması yapar.

KURULUM:
1. Gerekli kütüphaneleri yükleyin:
   pip install -r requirements.txt

ÇALIŞTIRMA ADIMLARI:
1. Veri Toplama: 'veri_toplama.py' (İsteğe bağlı, veriler csv olarak eklenmiştir).
2. Veri İşleme: 'veri_isleme.py' çalıştırılarak ham veri temizlenir.
3. Modelleme: 'modelleme.py' çalıştırılarak 4 farklı AI modeli eğitilir ve sonuçlar grafik olarak gösterilir.

DOSYALAR:
- ham_veriler.csv: Web scraping ile elde edilen ham veri.
- islenmis_veriler.csv: NLP işlemlerinden geçmiş temiz veri.