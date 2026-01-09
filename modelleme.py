import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from scipy.sparse import hstack # Özellikleri birleştirmek için
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

# --- 1. VERİ YÜKLEME VE ÖZEL FEATURE (Feature Engineering) ---
print("Veri yükleniyor...")
df = pd.read_csv("islenmis_veri.csv").dropna()

# [GEREKSİNİM: Custom Feature]
# Yorum uzunluğunu (kelime sayısı) yeni bir özellik olarak ekleyelim
# Mantık: Çok sinirli veya çok mutlu insanlar daha uzun/kısa yazabilir.
df['word_count'] = df['clean_text'].apply(lambda x: len(str(x).split()))

X_text = df['clean_text'].astype(str)
X_custom = df[['word_count']].values # Ekstra özellik
y = df['label']

# --- 2. VEKTÖRLEŞTİRME VE BİRLEŞTİRME ---
print("Özellik çıkarımı yapılıyor...")
tfidf = TfidfVectorizer(max_features=5000)
X_text_vec = tfidf.fit_transform(X_text)

# Metin vektörleri ile kelime sayısını birleştir (Matrix birleştirme)
# Artık modelimiz hem kelimelere hem de yorum uzunluğuna bakacak.
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_custom_scaled = scaler.fit_transform(X_custom) # Normalizasyon

X_final = hstack((X_text_vec, X_custom_scaled)).toarray() # Birleşmiş veri

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Veri Hazır! Boyut: {X_train.shape}")

results = []

# --- 3. MODELLER VE CROSS-VALIDATION ---

# A) Logistic Regression (Basit & Hızlı)
print("\n--> Logistic Regression (Cross-Validation)...")
lr = LogisticRegression(max_iter=1000)
# [GEREKSİNİM: 5-Fold Cross Validation]
cv_scores = cross_val_score(lr, X_train, y_train, cv=5)
print(f"5-Fold CV Scores: {cv_scores}")
print(f"Ortalama CV Başarısı: {cv_scores.mean():.4f}")

lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
results.append({"Model": "Logistic Regression", "Accuracy": accuracy_score(y_test, y_pred_lr)})

# B) Hyperparameter Tuning (Random Forest Üzerinde)
print("\n--> Random Forest (Grid Search / Hyperparameter Tuning)...")
# [GEREKSİNİM: Hyperparameter Tuning]
rf = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [50, 100],  # Ağaç sayısı
    'max_depth': [10, 20, None] # Derinlik
}
grid_search = GridSearchCV(rf, param_grid, cv=3, verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"En iyi parametreler: {grid_search.best_params_}")
best_rf = grid_search.best_estimator_
y_pred_rf = best_rf.predict(X_test)
results.append({"Model": "Random Forest (Tuned)", "Accuracy": accuracy_score(y_test, y_pred_rf)})

# C) Linear SVM
print("\n--> Linear SVM eğitiliyor...")
svm = LinearSVC(dual='auto', random_state=42)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
results.append({"Model": "Linear SVM", "Accuracy": accuracy_score(y_test, y_pred_svm)})

# D) Deep Learning (MLP) - Regularization Gösterimi
print("\n--> Deep Learning eğitiliyor...")
input_dim = X_train.shape[1]
model = Sequential()
model.add(Input(shape=(input_dim,)))
model.add(Dense(64, activation='relu'))
# [GEREKSİNİM: Regularization / Dropout]
model.add(Dropout(0.5)) 
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, verbose=0)

y_pred_prob_dl = model.predict(X_test)
y_pred_dl = (y_pred_prob_dl > 0.5).astype(int).flatten()
results.append({"Model": "Deep Learning", "Accuracy": accuracy_score(y_test, y_pred_dl)})

# --- 4. DETAYLI RAPORLAMA VE GÖRSELLEŞTİRME ---

# Sonuç Tablosu
print("\n################ SONUÇ TABLOSU ################")
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
print(results_df)

# [GEREKSİNİM: Classification Report (Precision, Recall, F1)]
best_model_name = results_df.iloc[0]['Model']
print(f"\nEN İYİ MODEL İÇİN DETAYLI RAPOR ({best_model_name})")
# Örnek olarak Logistic Regression raporunu basalım (Genelde en dengeli olandır)
print(classification_report(y_test, y_pred_lr))

# [GEREKSİNİM: ROC Curve]
fpr, tpr, thresholds = roc_curve(y_test, lr.predict_proba(X_test)[:, 1])
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(12, 5))

# Plot 1: ROC Curve
plt.subplot(1, 2, 1)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Logistic Regression)')
plt.legend(loc="lower right")

# Plot 2: Learning Curve (Deep Learning)
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Deep Learning: Bias-Variance Check')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()