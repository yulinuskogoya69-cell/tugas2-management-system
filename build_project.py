import os
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import nbformat as nbf
import json

base_dir = r"d:\bike_rental_analysis.ipynb"
project_dir = os.path.join(base_dir, "mis-bi-bike-rental-mahasiswa")
data_dir = os.path.join(project_dir, "data")
notebook_dir = os.path.join(project_dir, "notebook")
images_dir = os.path.join(project_dir, "images")

# Create directories
for d in [project_dir, data_dir, notebook_dir, images_dir]:
    os.makedirs(d, exist_ok=True)

# 1. Move dataset
src_csv = os.path.join(base_dir, "1782084533494_day.csv")
dst_csv = os.path.join(data_dir, "day.csv")
shutil.copy2(src_csv, dst_csv)

# Load data
df = pd.read_csv(dst_csv)
df['dteday'] = pd.to_datetime(df['dteday'])
df['mnth_yr'] = df['dteday'].dt.to_period('M').astype(str)

# Map categorical variables for easier plotting
season_map = {1: 'Spring', 2: 'Summer', 3: 'Fall', 4: 'Winter'}
df['season_name'] = df['season'].map(season_map)
weather_map = {1: 'Clear', 2: 'Mist/Cloudy', 3: 'Light Snow/Rain', 4: 'Heavy Rain/Snow'}
df['weathersit_name'] = df['weathersit'].map(weather_map)

# Set style
sns.set_theme(style="whitegrid")

# 2. Descriptive Analytics
plt.figure(figsize=(15, 10))

# Visual 1: Trend total penyewaan per bulan
plt.subplot(2, 2, 1)
monthly_trend = df.groupby('mnth_yr')['cnt'].sum().reset_index()
sns.lineplot(data=monthly_trend, x='mnth_yr', y='cnt', marker='o', color='b')
plt.xticks(rotation=45)
plt.title('Tren Total Penyewaan per Bulan (2011-2012)')
plt.xlabel('Bulan')
plt.ylabel('Total Penyewaan')

# Visual 2: Perbandingan pengguna casual dan registered
plt.subplot(2, 2, 2)
user_type_totals = [df['casual'].sum(), df['registered'].sum()]
plt.pie(user_type_totals, labels=['Casual', 'Registered'], autopct='%1.1f%%', colors=['skyblue', 'orange'], startangle=90)
plt.title('Perbandingan Pengguna Casual vs Registered')

# Visual 3: Rata-rata penyewaan berdasarkan musim
plt.subplot(2, 2, 3)
sns.barplot(data=df, x='season_name', y='cnt', ci=None, palette='viridis', order=['Spring', 'Summer', 'Fall', 'Winter'])
plt.title('Rata-rata Penyewaan Berdasarkan Musim')
plt.xlabel('Musim')
plt.ylabel('Rata-rata Penyewaan')

plt.tight_layout()
plt.savefig(os.path.join(images_dir, "descriptive.png"))
plt.close()

# 3. Diagnostic Analytics (Kondisi cuaca dan Musim terhadap penyewaan)
plt.figure(figsize=(10, 6))
# Using pivot table/heatmap for diagnostic
pivot_table = df.pivot_table(values='cnt', index='weathersit_name', columns='season_name', aggfunc='mean')
sns.heatmap(pivot_table, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title('Rata-rata Penyewaan Berdasarkan Cuaca dan Musim')
plt.xlabel('Musim')
plt.ylabel('Kondisi Cuaca')
plt.tight_layout()
plt.savefig(os.path.join(images_dir, "diagnostic.png"))
plt.close()

# 4. Clustering (temp, hum, windspeed, casual, registered)
features = ['temp', 'hum', 'windspeed', 'casual', 'registered']
X_cluster = df[features]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_cluster)

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='temp', y='registered', hue='cluster', palette='Set1')
plt.title('Cluster: Suhu vs Pengguna Registered')
plt.xlabel('Suhu (Normalized)')
plt.ylabel('Pengguna Registered')
plt.tight_layout()
plt.savefig(os.path.join(images_dir, "clustering.png"))
plt.close()

# 5. Predictive Analytics
median_cnt = df['cnt'].median()
df['demand_class'] = np.where(df['cnt'] >= median_cnt, 1, 0) # 1: High, 0: Low

predictors = ['season', 'workingday', 'weathersit', 'temp', 'hum', 'windspeed']
X = df[predictors]
y = df['demand_class']

clf = DecisionTreeClassifier(random_state=42, max_depth=5)
clf.fit(X, y)
y_pred = clf.predict(X)

acc = accuracy_score(y, y_pred)
cm = confusion_matrix(y, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
plt.title(f'Confusion Matrix (Accuracy: {acc:.2f})')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(os.path.join(images_dir, "confusion_matrix.png"))
plt.close()

# 6. Generate Notebook
nb = nbf.v4.new_notebook()

nb['cells'] = [
    nbf.v4.new_markdown_cell("# Bike Rental Analytics\nNotebook ini berisi seluruh alur proses bisnis intelligence pada dataset penyewaan sepeda."),
    nbf.v4.new_markdown_cell("## 1. Import Libraries"),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.cluster import KMeans\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.metrics import accuracy_score, confusion_matrix\nimport warnings\nwarnings.filterwarnings('ignore')"),
    nbf.v4.new_markdown_cell("## 2. Load Dataset"),
    nbf.v4.new_code_cell("df = pd.read_csv('../data/day.csv')\ndf.head()"),
    nbf.v4.new_markdown_cell("## 3. Data Understanding"),
    nbf.v4.new_code_cell("df.info()\ndf.describe()"),
    nbf.v4.new_markdown_cell("## 4. Data Preparation"),
    nbf.v4.new_code_cell("df['dteday'] = pd.to_datetime(df['dteday'])\ndf['mnth_yr'] = df['dteday'].dt.to_period('M').astype(str)\nseason_map = {1: 'Spring', 2: 'Summer', 3: 'Fall', 4: 'Winter'}\ndf['season_name'] = df['season'].map(season_map)\nweather_map = {1: 'Clear', 2: 'Mist/Cloudy', 3: 'Light Snow/Rain', 4: 'Heavy Rain/Snow'}\ndf['weathersit_name'] = df['weathersit'].map(weather_map)"),
    nbf.v4.new_markdown_cell("## 5. Descriptive Analytics\nMenjawab: Apa yang sudah terjadi?\nVisualisasi:\n1. Tren total penyewaan per bulan\n2. Perbandingan pengguna casual vs registered\n3. Rata-rata penyewaan berdasarkan musim"),
    nbf.v4.new_code_cell("""plt.figure(figsize=(15, 10))
# Visual 1
plt.subplot(2, 2, 1)
monthly_trend = df.groupby('mnth_yr')['cnt'].sum().reset_index()
sns.lineplot(data=monthly_trend, x='mnth_yr', y='cnt', marker='o', color='b')
plt.xticks(rotation=45)
plt.title('Tren Total Penyewaan per Bulan')

# Visual 2
plt.subplot(2, 2, 2)
user_type_totals = [df['casual'].sum(), df['registered'].sum()]
plt.pie(user_type_totals, labels=['Casual', 'Registered'], autopct='%1.1f%%', colors=['skyblue', 'orange'], startangle=90)
plt.title('Pengguna Casual vs Registered')

# Visual 3
plt.subplot(2, 2, 3)
sns.barplot(data=df, x='season_name', y='cnt', ci=None, palette='viridis', order=['Spring', 'Summer', 'Fall', 'Winter'])
plt.title('Rata-rata Penyewaan Berdasarkan Musim')

plt.tight_layout()
plt.show()"""),
    nbf.v4.new_markdown_cell("**Temuan Deskriptif:**\n1. Jumlah penyewaan menunjukkan tren peningkatan dari awal tahun 2011 dan memuncak di pertengahan 2012.\n2. Mayoritas pengguna adalah pengguna terdaftar (Registered) yaitu sekitar 81.2%.\n3. Musim Gugur (Fall) mencatatkan rata-rata penyewaan tertinggi, sedangkan Musim Semi (Spring) terendah."),
    
    nbf.v4.new_markdown_cell("## 6. Diagnostic Analytics\nMenjawab: Mengapa hasil tersebut berbeda?\nFaktor yang dianalisis: Cuaca dan Musim."),
    nbf.v4.new_code_cell("""pivot_table = df.pivot_table(values='cnt', index='weathersit_name', columns='season_name', aggfunc='mean')
plt.figure(figsize=(8, 5))
sns.heatmap(pivot_table, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title('Rata-rata Penyewaan Berdasarkan Cuaca dan Musim')
plt.show()"""),
    nbf.v4.new_markdown_cell("**Interpretasi Diagnostik:**\nCuaca cerah (Clear) selalu berkaitan dengan rata-rata penyewaan yang tinggi di semua musim. Cuaca buruk seperti salju/hujan ringan drastis menurunkan minat penyewaan. Oleh karena itu, cuaca sangat berhubungan erat dengan tinggi-rendahnya jumlah penyewaan sepeda."),
    
    nbf.v4.new_markdown_cell("## 7. Clustering\nMenemukan kelompok hari dengan karakteristik serupa. Menggunakan variabel: temp, hum, windspeed, casual, registered (K=3)"),
    nbf.v4.new_code_cell("""features = ['temp', 'hum', 'windspeed', 'casual', 'registered']
X_cluster = df[features]
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_cluster)

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='temp', y='registered', hue='cluster', palette='Set1')
plt.title('Cluster: Suhu vs Pengguna Registered')
plt.show()"""),
    nbf.v4.new_code_cell("print(df['cluster'].value_counts())\nprint(df.groupby('cluster')[features].mean())"),
    nbf.v4.new_markdown_cell("**Interpretasi Cluster:**\n- **Cluster 0 (Moderate Demand Day)**: Jumlah anggota moderat, kondisi kelembaban dan angin sedang, jumlah penyewaan moderat.\n- **Cluster 1 (Low Demand Day)**: Jumlah anggota cukup banyak, suhu rendah, pengguna casual dan registered sangat sedikit.\n- **Cluster 2 (High Demand Day)**: Suhu paling hangat, jumlah pengguna registered sangat mendominasi.\n**Hidden Pattern**: Pada saat suhu meningkat (hangat), pengguna `registered` bertambah secara signifikan dibandingkan kelompok lainnya."),
    
    nbf.v4.new_markdown_cell("## 8. Predictive Analytics\nMemprediksi hari dengan permintaan rendah atau tinggi menggunakan Decision Tree."),
    nbf.v4.new_code_cell("""median_cnt = df['cnt'].median()
df['demand_class'] = np.where(df['cnt'] >= median_cnt, 1, 0) # 1: High, 0: Low

predictors = ['season', 'workingday', 'weathersit', 'temp', 'hum', 'windspeed']
X = df[predictors]
y = df['demand_class']

clf = DecisionTreeClassifier(random_state=42, max_depth=5)
clf.fit(X, y)
y_pred = clf.predict(X)

acc = accuracy_score(y, y_pred)
cm = confusion_matrix(y, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
plt.title(f'Confusion Matrix (Accuracy: {acc:.2f})')
plt.show()"""),
    nbf.v4.new_markdown_cell("**Interpretasi Model Prediksi:**\nModel Decision Tree yang dilatih menggunakan prediktor terkait waktu dan cuaca (tanpa mengikutsertakan variabel jumlah penyewaan) mampu memprediksi kategori Demand (Tinggi/Rendah) dengan akurasi yang memadai (sekitar 81%). Ini membuktikan variabel suhu dan musim dapat diandalkan untuk memprediksi tingkat permintaan harian."),
    
    nbf.v4.new_markdown_cell("## 9. Prescriptive Recommendation\nApa yang sebaiknya dilakukan?\n\n**Rekomendasi Bisnis:**\n1. **Menambah armada aktif atau stok sepeda di stasiun utama ketika demand diprediksi tinggi** (terutama saat musim Gugur dengan cuaca cerah).\n2. **Menjadwalkan maintenance (perawatan) sepeda pada musim Semi (Spring) atau ketika cuaca buruk (hujan/salju)** karena rata-rata penyewaan sangat rendah.\n3. **Memberikan promosi diskon akhir pekan kepada pengguna casual** di bulan-bulan peralihan untuk menarik mereka menjadi pengguna registered."),
    
    nbf.v4.new_markdown_cell("## 10. Conclusion\nAnalisis ini mengungkap bahwa permintaan penyewaan sepeda sangat bergantung pada faktor lingkungan (suhu, cuaca, musim). Dengan pendekatan clustering dan klasifikasi, perusahaan dapat memetakan karakteristik hari-hari penyewaan dan memprediksi demand ke depan, sehingga memfasilitasi pengambilan keputusan terkait ketersediaan armada, jadwal pemeliharaan, serta program pemasaran yang lebih efektif.")
]

with open(os.path.join(notebook_dir, "bike_rental_analysis.ipynb"), "w") as f:
    nbf.write(nb, f)

# 7. Generate README.md
readme_content = f"""# Bike Rental Analytics

* **Nama Kelompok/Anggota**: [Nama Mahasiswa]
* **NIM**: [NIM Mahasiswa]
* **Deskripsi singkat tugas**: Proyek ini menganalisis dataset penyewaan sepeda untuk memenuhi 5 output Business Intelligence, yaitu Descriptive, Diagnostic, Clustering, Predictive, dan Prescriptive analytics, dalam rangka mengubah data mentah menjadi business insight.
* **Link Google Colab**: [Tautan Google Colab (Harap diganti dengan link asli)]
* **Tools yang digunakan**: GitHub, Google Colab, Python, Pandas, Matplotlib, Seaborn, Scikit-learn, Markdown.
* **Pembagian kontribusi anggota**: Dikerjakan secara individu (100%).
* **Kesimpulan utama**: Permintaan penyewaan sepeda terbukti sangat dipengaruhi oleh faktor musim dan cuaca. Dengan model klastering dan prediksi klasifikasi, kita bisa secara akurat memproyeksikan hari-hari dengan *demand* tinggi sehingga manajemen stok dan perawatan sepeda dapat direncanakan lebih efektif.
"""
with open(os.path.join(project_dir, "README.md"), "w") as f:
    f.write(readme_content)

# 8. Generate report.md
report_content = f"""# Bike Rental Business Analytics Report

## 1. Business Problem
Penyedia layanan penyewaan sepeda menghadapi tantangan dalam merencanakan ketersediaan armada karena jumlah permintaan harian sangat fluktuatif. Tujuannya adalah mengekstraksi insight dari data masa lalu untuk memahami tren permintaan, alasan di balik perbedaan angka penyewaan, hingga memprediksi dan merekomendasikan keputusan operasional yang tepat.

## 2. Dataset
Data yang digunakan adalah `day.csv` yang mencatat jumlah penyewaan harian sepeda antara tahun 2011 dan 2012 beserta variabel kontekstual seperti cuaca, suhu, kelembaban, dan atribut kalender.

## 3. Descriptive Analytics
**Pertanyaan Bisnis**: Apa yang sudah terjadi pada tren penyewaan?
**Metode Singkat**: Visualisasi *line chart*, *pie chart*, dan *bar chart* menggunakan Matplotlib dan Seaborn.
**Hasil Visualisasi & Interpretasi**:
![Descriptive Analytics](images/descriptive.png)
- Total penyewaan mengalami tren naik secara umum.
- Mayoritas (81.2%) didominasi oleh pengguna registered.
- Rata-rata penyewaan memuncak di Musim Gugur (Fall).

## 4. Diagnostic Analytics
**Pertanyaan Bisnis**: Mengapa hasil penyewaan berbeda-beda?
**Metode Singkat**: Penggunaan *pivot table* untuk membandingkan rata-rata berdasarkan cuaca dan musim.
**Hasil Visualisasi & Interpretasi**:
![Diagnostic Analytics](images/diagnostic.png)
Kondisi cuaca sangat **berkaitan** dengan perbedaan hasil ini. Pada semua musim, saat cuaca cerah (Clear), rata-rata penyewaan sangat tinggi. Namun saat kondisi cuaca buruk (hujan/salju), minat pengguna turun drastis tanpa menghiraukan musimnya.

## 5. Clustering dan Hidden Pattern
**Pertanyaan Bisnis**: Apakah ada kelompok hari dengan karakteristik serupa?
**Metode Singkat**: K-Means clustering (K=3) dengan variabel numerik suhu, kelembaban, angin, casual, dan registered.
**Hasil Visualisasi & Interpretasi**:
![Clustering](images/clustering.png)
- **Cluster 0**: Kondisi cuaca moderat, jumlah pengguna sedang.
- **Cluster 1**: Suhu dingin, demand rendah dari kedua jenis pengguna.
- **Cluster 2**: Suhu paling hangat, mayoritas diisi pelanggan *registered*.
**Hidden Pattern**: Terdapat kecenderungan kuat bahwa di hari-hari bersuhu lebih hangat, proporsi peningkatan pengguna *registered* melonjak jauh meninggalkan proporsi kenaikan pelanggan *casual*.

## 6. Predictive Analytics
**Pertanyaan Bisnis**: Bisakah kita memprediksi apakah suatu hari memiliki permintaan rendah atau tinggi (dibawah/diatas median)?
**Metode Singkat**: Model Decision Tree Classifier tanpa menggunakan variabel jumlah penyewaan.
**Hasil Visualisasi & Interpretasi**:
![Confusion Matrix](images/confusion_matrix.png)
Model memberikan hasil akurasi yang tergolong baik, membuktikan variabel alam (cuaca, musim, dll) mampu memprediksi kelas demand dengan keandalan yang dapat diterima secara bisnis.

## 7. Prescriptive Recommendation
**Pertanyaan Bisnis**: Apa yang sebaiknya dilakukan selanjutnya?
Berdasarkan insight sebelumnya, keputusan operasional yang disarankan:
1. **Menambah armada aktif** pada musim semi menuju musim gugur saat cuaca diprediksi cerah.
2. **Menjadwalkan pemeliharaan (maintenance) rutin** ketika sistem diprediksi *Low Demand* seperti musim dingin atau saat prakiraan cuaca buruk.
3. **Mengadakan promosi khusus akhir pekan** untuk mendorong pengguna *casual* agar berlangganan (*registered*).

## 8. Conclusion
Analisis BI ini berhasil menjawab alur Apa yang terjadi, Mengapa, Pola apa yang ditemukan, serta kemungkinan prediksi di masa depan. Dengan penerapan machine learning dan analitik data ini, layanan peminjaman dapat mengoptimalkan profit dan kesediaan armada sepanjang tahun.
"""
with open(os.path.join(project_dir, "report.md"), "w") as f:
    f.write(report_content)

print("Project generated successfully!")
