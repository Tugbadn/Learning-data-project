from google_play_scraper import Sort, reviews_all
import pandas as pd
import time

# Hedef Uygulamaların ID'leri (Google Play URL'sindeki id= kısmı)
# Farklı türde uygulamalar seçtik ki kelime çeşitliliği olsun.
app_ids = [
    'com.instagram.android',   # Instagram
    'com.spotify.music',       # Spotify
    'com.zhiliaoapp.musically', # TikTok
    'com.twitter.android',     # X (Twitter)
    'com.netflix.mediaclient'  # Netflix
]

data = []

print("--- GOOGLE PLAY VERİ TOPLAMA BAŞLIYOR ---")

for app_id in app_ids:
    print(f"'{app_id}' için veriler çekiliyor... (Biraz sürebilir)")
    
    try:
        # reviews_all fonksiyonu tüm yorumları çekmeye çalışır
        # Biz bunu kısıtlayalım ki çok uzun sürmesin, count parametresi olmasa da
        # kütüphane genelde hızlıdır. Eğer çok uzun sürerse 'reviews' fonksiyonuna geçeriz.
        
        # Daha kontrollü çekim için 'reviews' fonksiyonunu döngüyle kullanalım
        from google_play_scraper import reviews
        
        result, _ = reviews(
            app_id,
            lang='en', # İngilizce yorumlar
            country='us', # ABD mağazası
            sort=Sort.NEWEST, # En yeniler
            count=600 # Her uygulamadan 600 yorum al (Toplam 3000 yapar)
        )

        for review in result:
            data.append({
                "source": "GooglePlay",
                "app_name": app_id,
                "text": review['content'],
                "rating": review['score']
            })
            
        print(f" -> {len(result)} yorum alındı.")
        time.sleep(1) # Nezaketen bekleme

    except Exception as e:
        print(f"Hata ({app_id}): {e}")

# Kaydet
if len(data) > 0:
    df = pd.DataFrame(data)
    
    # Veri setini karıştıralım
    df = df.sample(frac=1).reset_index(drop=True)
    
    df.to_csv("proje_verisi.csv", index=False)
    print(f"\n✅ İŞLEM TAMAM! Toplam {len(df)} satır veri 'proje_verisi.csv' dosyasına kaydedildi.")
    print(df.head())
    print(f"\nDağılım:\n{df['rating'].value_counts()}")
else:
    print("\n❌ Veri çekilemedi.")