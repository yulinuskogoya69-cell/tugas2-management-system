# Bike Rental Business Analytics Report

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
