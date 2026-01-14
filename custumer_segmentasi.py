# Step 1: Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans

import warnings
warnings.filterwarnings('ignore')

# Step 2: Load the Dataset 
df = pd.read_csv('new.csv')
df.head()


# Step 3: Pra-pemrosesan Data
df.info()
df.describe().T

# Untuk memeriksa nilai null dalam himpunan data

for col in df.columns:
    temp = df[col].isnull().sum()
    if temp > 0:
        print(f'Column {col} contains {temp} null values.') 

# kita dapat menjatuhkannya karena tidak akan banyak mempengaruhi kumpulan data
df = df.dropna() 
print("Total values in the dataset after removing the null values:", len(df)) 

# Untuk menemukan jumlah total nilai unik di setiap kolom
df.nunique()

# Menginversi kolom 'Dt_Customer' menjadi 3 kolom: 'day', 'month', dan 'year'
parts = df["Dt_Customer"].str.split("-", n=3, expand=True) 
df["day"] = parts[0].astype('int') 
df["month"] = parts[1].astype('int') 
df["year"] = parts[2].astype('int')

# Menghapus kolom yang tidak diperlukan
df.drop(['Z_CostContact', 'Z_Revenue', 'Dt_Customer'], 
        axis=1, 
        inplace=True)


# Step 4: Visualisasi dan Analisis Data 
floats, objects = [], [] 
for col in df.columns: 
    if df[col].dtype == object: 
        objects.append(col) 
    elif df[col].dtype == float: 
        floats.append(col) 
 
print(objects) 
print(floats) 

# Untuk mendapatkan plot hitungan untuk kolom objek tipe data
plt.subplots(figsize=(15, 10)) 
for i, col in enumerate(objects): 
    plt.subplot(2, 2, i + 1) 
    sb.countplot(df[col]) 
plt.show() 

# Periksa value_counts Marital_Status data. 
df['Marital_Status'].value_counts() 

# Perbandingan fitur sehubungan dengan nilai respons. 
plt.subplots(figsize=(15, 10)) 
for i, col in enumerate(objects):
    plt.subplot(2, 2, i + 1)
    
    df_melted = df.melt(id_vars=[col], value_vars=['Response'], var_name='hue') 
    sb.countplot(x=col, hue='value', data=df_melted) 
    plt.show()

# Pengkodean Label
for col in df.columns: 
    if df[col].dtype == object: 
        le = LabelEncoder() 
        df[col] = le.fit_transform(df[col])

# Memvisualisasikan korelasi antara berbagai fitur kumpulan data. Mari kita berikan nilai 0,8
plt.figure(figsize=(15, 15)) 
sb.heatmap(df.corr() > 0.8, annot=True, cbar=False) 
plt.show()

# Standardisasi: Ini mengurangi rata-rata menjadi '0' dan standar deviasi menjadi '1'.
scaler = StandardScaler() 
data = scaler.fit_transform(df) 

# Step 5: Segmentasi
from sklearn.manifold import TSNE 
model = TSNE(n_components=2, random_state=0) 
tsne_data = model.fit_transform(df) 
plt.figure(figsize=(7, 7)) 
plt.scatter(tsne_data[:, 0], tsne_data[:, 1]) 
plt.show() 

# KMeans Clustering 
error = [] 
for n_clusters in range(1, 21): 
    model = KMeans(init='k-means++', 
        n_clusters=n_clusters, 
        max_iter=500, 
        random_state=22) 
    model.fit(df) 
    error.append(model.inertia_)

# Di sini inersia tidak lain adalah jumlah jarak kuadrat di dalam kelompok.
plt.figure(figsize=(10, 5)) 
sb.lineplot(x=range(1, 21), y=error) 
sb.scatterplot(x=range(1, 21), y=error) 
plt.show() 

# k = 6 adalah jumlah cluster optimal yang harus dibuat karena setelah k = 6 nilai inersia tidak menurun secara drastis.
model = KMeans(init='k-means++', 
        n_clusters=5, 
        max_iter=500, 
        random_state=22) 
segments = model.fit_predict(df) 

# Scatterplot akan digunakan untuk melihat semua 6 cluster yang dibentuk oleh KMeans Clustering.
plt.figure(figsize=(7, 7))

df_tsne = pd.DataFrame({'x': tsne_data[:, 0], 'y': tsne_data[:, 1], 'segment': segments}) 

sb.scatterplot(x='x', y='y', hue='segment', data=df_tsne) 
plt.show()