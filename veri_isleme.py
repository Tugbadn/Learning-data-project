import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 1. Gerekli NLTK paketlerini indir (İlk çalışmada gereklidir)
print("Dil kütüphaneleri yükleniyor...")
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt') # Tokenizer için gerekli olabilir (bazı sürümlerde)

# 2. Veriyi Yükle
df = pd.read_csv("proje_verisi.csv")
print(f"Ham veri sayısı: {len(df)}")

# 3. Sınıflandırma (Labeling) İşlemi
# 1-2 Puan -> 0 (Negatif)
# 4-5 Puan -> 1 (Pozitif)
# 3 Puan   -> Çıkar (Nötr)
def etiketle(score):
    if score <= 2:
        return 0
    elif score >= 4:
        return 1
    else:
        return -1 # Nötr

df['label'] = df['rating'].apply(etiketle)

# Nötr (3 puan) olanları veri setinden atalım
df = df[df['label'] != -1].copy()
print(f"Nötr veriler çıkarıldıktan sonra kalan: {len(df)}")

# 4. Metin Temizleme Fonksiyonu
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def temizle(text):
    # a. Metin boşsa veya string değilse boş döndür
    if not isinstance(text, str):
        return ""
    
    # b. Küçük harfe çevir
    text = text.lower()
    
    # c. Özel karakterleri, sayıları ve emojileri kaldır (Sadece harfler kalsın)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # d. Kelimelere ayır (Tokenization - basit split ile)
    words = text.split()
    
    # e. Stopwords temizliği ve Lemmatization (Kök bulma)
    # Örn: "running" -> "run", "better" -> "good" (wordnet yeteneğine göre)
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    # f. Tekrar cümleye çevir
    return " ".join(cleaned_words)

print("Metinler temizleniyor (Bu işlem biraz sürebilir)...")
df['clean_text'] = df['text'].apply(temizle)

# Boş kalan satırları temizle (Temizlik sonrası bazı yorumlar tamamen silinmiş olabilir)
df = df[df['clean_text'] != ""]

# 5. Sonuçları Kaydet
# Model eğitimi için sadece 'clean_text' ve 'label' lazım
final_df = df[['clean_text', 'label']]
final_df.to_csv("islenmis_veri.csv", index=False)

print("\n✅ İŞLEM TAMAM!")
print(f"Son veri sayısı: {len(final_df)}")
print("\nÖrnek Veri:")
print(final_df.head())

# Sınıf Dağılımını Göster (Dengesizlik var mı?)
print("\nSınıf Dağılımı (0: Negatif, 1: Pozitif):")
print(final_df['label'].value_counts())