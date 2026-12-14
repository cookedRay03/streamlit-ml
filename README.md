# 1. Dataset
* **Link:** https://zenodo.org/records/20323824
* **Path:** dataset/0_dataset_keluhan_raw.csv

<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>app_name</th>
      <th>content</th>
      <th>score</th>
      <th>at</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ShopeePay</td>
      <td>ga ngerti lagi sama shopee, kurirnya gada yg g...</td>
      <td>1</td>
      <td>2026-04-27 17:06:38</td>
    </tr>
    <tr>
      <td>ShopeePay</td>
      <td>apa si masa beberapa kali paket saya tidak di ...</td>
      <td>1</td>
      <td>2026-04-27 17:03:52</td>
    </tr>
    <tr>
      <td>ShopeePay</td>
      <td>akun shoppe pay KTP udh terdaftar tapi ga bisa...</td>
      <td>1</td>
      <td>2026-04-27 16:58:36</td>
    </tr>
    <tr>
      <td>ShopeePay</td>
      <td>parah sekarang.</td>
      <td>1</td>
      <td>2026-04-27 16:53:58</td>
    </tr>
    <tr>
      <td>ShopeePay</td>
      <td>ngak lagi belanja di sini .</td>
      <td>1</td>
      <td>2026-04-27 16:53:14</td>
    </tr>
  </tbody>
</table>
</div>

* **Dimensi Dataset:** (5797, 4)

|Column|Non-Null Count|Dtype|
|:--|:--|:--|
|0|app_name 5797 non-null|object|
|1 |content 5797 non-null|object|
|2 |score 5797 non-null|int64|
|3 |at 5797 non-null|object|

dtypes: int64(1), object(3)

# 2. Preprocessing
* **Feature Selection: spare only content + add id**
<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>id</th>
      <th>content</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>ga ngerti lagi sama shopee, kurirnya gada yg g...</td>
    </tr>
    <tr>
      <td>2</td>
      <td>apa si masa beberapa kali paket saya tidak di ...</td>
    </tr>
    <tr>
      <td>3</td>
      <td>akun shoppe pay KTP udh terdaftar tapi ga bisa...</td>
    </tr>
    <tr>
      <td>4</td>
      <td>parah sekarang.</td>
    </tr>
    <tr>
      <td>5</td>
      <td>ngak lagi belanja di sini .</td>
    </tr>
  </tbody>
</table>
</div>

* **Preprocessing code:** main_programs/step-1-preprocessing.ipynb 
* **Custom normalization dictionary (gemini) line 1-1300 (13 iterations):**  utilities/normalization_dictionary/*.json
280 + 256 + 175 + 181 + 212 + 190 + 149 + 171 + 60 + 135 + 147 + 115 + 86 = 257
* **Custom stopwords dictionary (gemini):** utilities/indo_stopwords.json
* **Final preprocessing:** dataset/1_dataset_keluhan_cleaned.csv

<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>id</th>
      <th>content</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>tidak mengerti sama shopee kurirnya tidak gera...</td>
    </tr>
    <tr>
      <td>2</td>
      <td>masa kali paket tidak antar rumah malah dikemb...</td>
    </tr>
    <tr>
      <td>3</td>
      <td>akun shopee pay ktp terdaftar tidak kembalikan</td>
    </tr>
    <tr>
      <td>4</td>
      <td>parah sekarang</td>
    </tr>
    <tr>
      <td>5</td>
      <td>tidak belanja</td>
    </tr>
  </tbody>
</table>
</div>

# TF-IDF | Sentence Embedding
Saya memilih TF-IDF dan Sentence Embedding karena penelitian ini ingin membandingkan dua pendekatan representasi teks yang memiliki karakteristik berbeda, yaitu pendekatan statistik berbasis bobot kata dan pendekatan semantik berbasis makna kalimat.

Saya tidak hanya ingin mencari representasi yang menghasilkan performa terbaik, tetapi juga mengetahui bagaimana perbedaan pendekatan representasi tersebut memengaruhi hasil clustering dan klasifikasi pada data pengaduan berbahasa Indonesia.

| Alternatif | Alasan tidak dijadikan metode utama |
| :--- | :--- | 
| Bag of Words | Tidak memperhitungkan tingkat kepentingan kata seperti TF-IDF. |
| Word2Vec | Menghasilkan representasi kata, sehingga perlu pendekatan tambahan untuk merepresentasikan satu kalimat atau dokumen. |
| FastText | Memperhatikan subkata, tetapi tetap membutuhkan agregasi untuk representasi kalimat. |
| BERT | Model kontekstual yang lebih kompleks; Sentence Embedding dapat menjadi representasi kalimat yang lebih praktis untuk dibandingkan dengan TF-IDF. |

Parameter yang digunakan (TF-IDF & SE):
 
| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
| :-- | :-- | :-- | :-- |
| `ngram_range` | `(1, 2)` | `(1,1)`, `(1,2)`, `(1,3)`, `(2,2)`, dan seterusnya | Menggunakan unigram dan bigram agar kata dan kombinasi dua kata dapat dikenali. |
| `min_df` | `1` (default) | Integer atau float, misalnya `1`, `2`, `3`, `0.01` | Mempertahankan kata yang muncul setidaknya pada sejumlah dokumen tertentu. |
| `max_df` | `1.0` (default) | Integer atau float, misalnya `0.90`, `0.95`, `1.0` | Tidak membuang kata yang sering muncul, termasuk kata negasi seperti "tidak". |
| `use_idf` | `True` | `True`, `False` | Menggunakan pembobotan IDF agar kata yang lebih informatif mendapatkan bobot berbeda. |
| `smooth_idf` | `True` | `True`, `False` | Menggunakan smoothing untuk menghindari permasalahan perhitungan IDF pada fitur tertentu. |
| `norm` | `"l2"` | `"l1"`, `"l2"`, `None` | Menyamakan panjang vektor dokumen agar perbedaan panjang ulasan tidak terlalu mendominasi. |
| `dtype` | `np.float32` | `np.float32`, `np.float64` | Menghemat penggunaan memori saat mengolah matriks fitur. |
| `sublinear_tf` | `False` (default) | `True`, `False` | Mengatur apakah frekuensi kata menggunakan skala logaritmik untuk mengurangi pengaruh pengulangan kata. |

| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
|---|---|---|---|
| `model_name` | `paraphrase-multilingual-MiniLM-L12-v2` | Berbagai model Sentence Transformer, seperti `all-MiniLM-L6-v2`, `paraphrase-multilingual-mpnet-base-v2`, dan lainnya | Memilih model multilingual yang mendukung bahasa Indonesia untuk menangkap kemiripan makna kalimat. |
| `batch_size` | `32` | Bilangan positif, misalnya `8`, `16`, `32`, `64` | Memproses dokumen secara bertahap agar penggunaan memori lebih efisien. |
| `normalize_embeddings` | `True` | `True`, `False` | Melakukan normalisasi L2 pada embedding agar sesuai untuk pengukuran kemiripan berbasis cosine. |
| `convert_to_numpy` | `True` | `True`, `False` | Menghasilkan embedding dalam bentuk NumPy agar mudah diproses menggunakan library Python lainnya. |
| `show_progress_bar` | `True` | `True`, `False` | Menampilkan perkembangan proses encoding agar pengguna dapat memantau proses komputasi. |
| `float_format` | `"%.8f"` | Contohnya `"%.4f"`, `"%.6f"`, `"%.8f"` | Menentukan jumlah angka desimal yang disimpan pada CSV untuk menjaga presisi hasil embedding. |

# K-Meanns | DBSCAN
Saya memilih K-Means dan DBSCAN karena keduanya mewakili dua pendekatan clustering yang berbeda. K-Means menggunakan pendekatan partisi dengan jumlah cluster yang ditentukan sebelumnya, sedangkan DBSCAN menggunakan pendekatan kepadatan yang tidak mengharuskan penentuan jumlah cluster di awal.

Dengan membandingkan keduanya, saya ingin mengetahui pendekatan mana yang lebih sesuai untuk menemukan kelompok topik pada data pengaduan yang memiliki karakteristik dan panjang teks yang beragam.

| Alternatif | Mengapa tidak dipilih sebagai metode utama? | 
| :--- | :---
| Hierarchical Clustering | Dapat membentuk hierarki cluster, tetapi proses komputasinya dapat menjadi lebih berat ketika jumlah data meningkat. |
| Agglomerative Clustering | Memerlukan pemilihan linkage dan metrik jarak yang sesuai. Tidak menjadi fokus perbandingan penelitian ini. |
| Gaussian Mixture Model | Mengasumsikan data dapat dimodelkan melalui distribusi probabilistik tertentu, yang belum tentu sesuai dengan distribusi representasi teks. |
| HDBSCAN | Merupakan pengembangan berbasis kepadatan yang lebih fleksibel, tetapi penelitian ini memilih DBSCAN sebagai pendekatan dasar berbasis kepadatan. |

HDBSCAN memang memiliki kelebihan dalam menangani variasi kepadatan cluster. Namun, penelitian ini membatasi perbandingan pada K-Means dan DBSCAN untuk mengevaluasi dua pendekatan dasar yang berbeda, yaitu partisi dan kepadatan. HDBSCAN dapat menjadi pengembangan penelitian selanjutnya.

Parameter yang digunakan (TF-IDF x K-Means, Logistic Regression & Sentence Embedding x K-Means, Logistic Regression)

| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
|---|---|---|---|
| `eps` | `0.72` | Nilai float positif, misalnya `0.3`, `0.5`, `0.7`, `0.8`, `0.9` | Menentukan radius kedekatan antar dokumen. Nilai dipilih berdasarkan analisis k-distance untuk menentukan batas kepadatan cluster. |
| `min_samples` | `10` | Integer positif, misalnya `3`, `5`, `10`, `15`, `20` | Menentukan jumlah minimum dokumen dalam suatu lingkungan agar dianggap sebagai daerah padat. Nilai 10 digunakan untuk menghindari terbentuknya cluster yang terlalu kecil. |
| `metric` | `"cosine"` | `"euclidean"`, `"cosine"`, `"manhattan"`, dan metrik lainnya | Cosine digunakan karena lebih sesuai untuk mengukur kemiripan arah vektor TF-IDF dibandingkan jarak berdasarkan besar vektor. |
| `algorithm` | `"brute"` | `"auto"`, `"ball_tree"`, `"kd_tree"`, `"brute"` | Brute force digunakan untuk menghitung jarak secara langsung dan mendukung penggunaan cosine distance. |
| `n_jobs` | `-1` | `None`, `-1`, atau bilangan integer | Menggunakan seluruh prosesor yang tersedia untuk mempercepat perhitungan tetangga. |

| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
|---|---|---|---|
| `n_clusters` | `10` | Bilangan integer positif, misalnya `5`, `8`, `10`, `12`, `15` | Menentukan jumlah cluster yang dibentuk. Nilai 10 digunakan sebagai konfigurasi awal untuk mengeksplorasi kelompok topik pengaduan. |
| `init` | `"k-means++"` | `"k-means++"`, `"random"`, atau callable | K-Means++ digunakan untuk memilih centroid awal yang lebih tersebar sehingga membantu proses inisialisasi. |
| `n_init` | `20` | Integer positif atau `"auto"` | Menjalankan proses clustering dengan beberapa inisialisasi berbeda untuk mengurangi ketergantungan terhadap pemilihan centroid awal. |
| `max_iter` | `300` | Bilangan integer positif | Membatasi jumlah iterasi maksimum agar proses clustering tidak berjalan tanpa batas. |
| `tol` | `1e-4` | Bilangan float non-negatif | Menentukan batas toleransi perubahan untuk menghentikan iterasi ketika konvergensi tercapai. |
| `random_state` | `42` | Integer atau `None` | Menjaga hasil eksperimen tetap konsisten dan dapat direproduksi. |
| `algorithm` | `"lloyd"` | `"lloyd"`, `"elkan"` | Menggunakan algoritma Lloyd yang umum digunakan dan mendukung matriks sparse. |

| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
|---|---|---|---|
| `n_clusters` | `10` | Bilangan integer positif, misalnya `5`, `8`, `10`, `12`, `15` | Menentukan jumlah cluster. Nilai 10 digunakan agar dapat membandingkan hasil dengan K-Means + TF-IDF. |
| `init` | `"k-means++"` | `"k-means++"`, `"random"`, atau callable | Memilih centroid awal yang lebih tersebar untuk membantu proses inisialisasi. |
| `n_init` | `20` | Integer positif atau `"auto"` | Menjalankan clustering dengan beberapa inisialisasi untuk mengurangi ketergantungan pada centroid awal. |
| `max_iter` | `300` | Bilangan integer positif | Membatasi jumlah iterasi maksimum dalam proses clustering. |
| `tol` | `1e-4` | Bilangan float non-negatif | Menentukan toleransi perubahan untuk menghentikan iterasi ketika konvergensi tercapai. |
| `random_state` | `42` | Integer atau `None` | Menjaga hasil eksperimen tetap konsisten dan dapat direproduksi. |
| `algorithm` | `"lloyd"` | `"lloyd"`, `"elkan"` | Menggunakan algoritma Lloyd yang umum digunakan untuk proses clustering. |

| Parameter | Nilai yang Digunakan | Opsi yang Tersedia | Alasan Pemilihan |
|---|---|---|---|
| `eps` | `0.22` | Nilai float positif, misalnya `0.10`, `0.15`, `0.20`, `0.22`, `0.25`, `0.30` | Menentukan radius kedekatan antar dokumen. Nilai dipilih berdasarkan analisis k-distance dan pengujian di sekitar titik siku. |
| `min_samples` | `10` | Integer positif, misalnya `3`, `5`, `10`, `15`, `20` | Menentukan jumlah minimum dokumen dalam suatu lingkungan agar dianggap sebagai daerah padat. |
| `metric` | `"cosine"` | `"cosine"`, `"euclidean"`, `"manhattan"`, dan metrik lainnya | Cosine digunakan karena sesuai untuk mengukur kemiripan arah vektor embedding semantik. |
| `algorithm` | `"brute"` | `"auto"`, `"ball_tree"`, `"kd_tree"`, `"brute"` | Brute force digunakan untuk menghitung jarak secara langsung dan mendukung cosine distance. |
| `n_jobs` | `-1` | `None`, `-1`, atau bilangan integer | Menggunakan seluruh prosesor yang tersedia untuk mempercepat perhitungan tetangga. |

# Silhouette Score, DBI, dan CHI
Saya menggunakan ketiga metrik tersebut karena masing-masing memiliki perspektif evaluasi yang berbeda. Saya tidak ingin menentukan kualitas clustering hanya berdasarkan satu metrik. Dengan menggunakan ketiganya, saya dapat melihat kualitas cluster dari aspek kekompakan, pemisahan, dan variasi antarcluster.

| Alternatif | Alasan tidak digunakan |
|--------|--------|
| Inertia | Hanya mengukur jumlah kuadrat jarak data terhadap centroid. Tidak cukup untuk menilai kualitas clustering secara keseluruhan. |
| Dunn Index | Dapat digunakan, tetapi lebih sensitif terhadap jarak antardata ekstrem dan tidak dipilih dalam rancangan evaluasi penelitian ini. |
| Gap Statistic | Membutuhkan pembandingan dengan distribusi data referensi sehingga proses evaluasinya lebih kompleks. |

Mengapa tidak cukup menggunakan satu metrik? Misalnya, suatu konfigurasi menghasilkan Silhouette Score lebih tinggi, tetapi DBI-nya juga lebih tinggi. Dengan beberapa metrik, kamu bisa melihat bahwa hasil evaluasinya tidak selalu sejalan.

Hasil:
![Diagram alur penelitian](visualization/clustering_chi.png)
![Diagram alur penelitian](visualization/clustering_dbi.png)
![Diagram alur penelitian](visualization/clustering_silhouette.png)

# SVM | Logistic Regression
Saya memilih SVM dan Logistic Regression karena keduanya merupakan algoritma klasifikasi yang dapat digunakan untuk data teks berdimensi tinggi. Keduanya juga memiliki pendekatan pembelajaran yang berbeda. SVM berfokus pada pencarian batas pemisah dengan margin maksimal, sedangkan Logistic Regression memodelkan probabilitas keanggotaan kelas.

Dengan menggunakan keduanya, saya dapat membandingkan apakah pendekatan berbasis margin atau pendekatan probabilistik memberikan hasil yang lebih baik pada representasi teks yang digunakan.

| Alternatif | Mengapa tidak dipilih? |
|--------|--------|
| Naive Bayes | Menggunakan asumsi independensi antarfitur yang mungkin tidak sepenuhnya sesuai dengan hubungan antarkata dalam teks. |
| Decision Tree | Dapat mengalami kesulitan dalam menentukan pemisahan yang optimal pada fitur teks berdimensi tinggi dan sparse. |
| Random Forest | Membutuhkan banyak pohon keputusan dan bukan pilihan pertama yang saya gunakan untuk baseline klasifikasi teks berdimensi tinggi. |
| KNN | Prediksi bergantung pada perhitungan kedekatan dengan data training sehingga dapat menjadi mahal pada data berdimensi tinggi. |
| Neural Network | Memerlukan pertimbangan arsitektur, data, dan proses pelatihan yang lebih kompleks. |

# Confusion Matrix
Saya menggunakan Confusion Matrix karena evaluasi klasifikasi tidak cukup hanya melihat jumlah prediksi yang benar secara keseluruhan. Saya perlu mengetahui kelas mana yang berhasil diprediksi dan kelas mana yang sering tertukar. Hal ini penting karena distribusi kategori pengaduan berpotensi tidak seimbang.

| Alternatif | Mengapa tidak cukup digunakan sendiri? |
|--------|--------|
| Accuracy | Tidak menunjukkan distribusi kesalahan pada setiap kelas dan dapat menyesatkan pada data tidak seimbang. |
| Precision | Hanya memperhatikan ketepatan prediksi positif untuk suatu kelas. |
| Recall | Hanya memperhatikan kemampuan menemukan seluruh data aktual pada suatu kelas. |
| F1-Score | Memberikan keseimbangan precision dan recall, tetapi tidak memperlihatkan secara langsung kelas mana yang tertukar. |
| ROC-AUC | Mengukur kemampuan pemisahan kelas berdasarkan berbagai threshold, tetapi tidak menggambarkan pola kesalahan per kelas secara langsung. |

Jadi, Confusion Matrix bukan pengganti Precision, Recall, atau F1-Score. Justru metrik-metrik tersebut dapat dihitung atau diturunkan dari Confusion Matrix.




3AA (TF-IDF, K-Means)
3AB (TF-IDF, DBSCAN)
3BA (Sentence Embedding, K-Means) OO
3BB (Sentence Embedding, DBSCAN)

0 - kurir, pengiriman, lambat
1 - biaya, mahal, potongan, pelit,  
2 - iklan
3 - saldo, uang, dana
4 - dompet digital (dana, gopay, ovo)
5 - akun, admin, nomor hp/kontak
6 - aplikasi, fitur, 
7 - tidak/negasi -> (n_gram-2,2)
8 - internet, sistem, update
9 - kalimat positif (ada outlier)

tahap:
1. Tujuan
2. Hasil
3. Metode (pipeline)
4. Tuning \ Parameter
5. Apa yang sudah dicoba

