# Eksperimen Tokenisasi & Model Bahasa N-gram

## 1. Corpus

Corpus dibuat sendiri (bukan hasil scraping/copy dari sumber lain), berbahasa Indonesia, dengan topik **industri vending machine** — sengaja dipilih karena selaras dengan proyek dashboard yang sedang dikerjakan.

| Metrik | Nilai |
|---|---|
| Total kata (whitespace split) | **2.058 kata** |
| Total karakter | 15.859 |
| Jumlah paragraf | 21 |

File: `corpus.txt`

## 2. Metode Tokenisasi yang Dicoba

| # | Metode | Deskripsi |
|---|---|---|
| 1 | **Whitespace** | `text.split()` — paling sederhana, tanda baca masih lekat ke kata (`"otomatis."`) |
| 2 | **Regex word-level** | `\w+` vs `[^\w\s]` dipisah, teks di-lowercase. Tanda baca jadi token tersendiri |
| 3 | **Character-level** | Setiap karakter (termasuk spasi) jadi satu token |
| 4 | **Subword (BPE)** | Byte Pair Encoding sederhana, dilatih sendiri dari corpus, 150 merge |

Model bahasa: **trigram dengan Laplace (add-one) smoothing**, dilatih ulang dari nol untuk setiap skema tokenisasi (train/test split 90:10, kontigu).

## 3. Hasil Eksperimen

| Metode | #Token | Vocab Size | OOV Rate (test) | Perplexity (test) |
|---|---|---|---|---|
| Whitespace | 2.058 | 805 | 28,2% | **768,84** |
| Regex word-level | 2.245 | 694 | 22,2% | **655,14** |
| Character-level | 15.859 | 46 | 0,0% | **8,44** |
| Subword (BPE, 150 merge) | 6.919 | 174 | 0,0% | **102,58** |

Contoh hasil generasi teks (greedy/weighted sampling dari trigram model):

- **Whitespace**: *"Industri vending machine yang mengumpulkan data transaksi digital dan informasi pribadi pengguna melalui aplikasi pendukung. Operator wajib memastikan bahwa produk yang disesuaikan dengan preferensi konsumen yang terus berubah..."*
- **Regex word-level**: *"industri vending machine sebenarnya tidak memerlukan tenaga kerja dalam jumlah besar dibandingkan bisnis ritel konvensional . pada awalnya vending machine modern dilengkapi dengan teknologi pengenalan wajah..."*
- **Character-level**: *"Indaktumendekan jual mesinpat"* (tidak bermakna)
- **Subword (BPE)**: *"industri vending machine terdekat dari berbagai sumber daerah ditepan seg"* (sebagian bermakna, sebagian pecahan subword aneh)

## 4. Analisis

### 4.1 Perplexity sangat dipengaruhi oleh ukuran vocab, bukan murni "kualitas" model

Perplexity character-level (8,44) jauh lebih rendah dari word-level (768,84) — **bukan** karena model karakter "lebih pintar", melainkan karena vocab-nya hanya 46 simbol (huruf, spasi, tanda baca). Pada vocab yang kecil, peluang menebak token berikutnya secara acak saja sudah cukup besar, sehingga skor perplexity rendah secara matematis tetapi tidak mencerminkan pemahaman bahasa yang lebih baik. Ini terbukti dari hasil generasi teks character-level yang sama sekali tidak membentuk kata yang valid (*"Indaktumendekan jual mesinpat"*).

**Kesimpulan**: perplexity hanya bisa dibandingkan secara adil antar model dengan unit tokenisasi yang *sama*, bukan lintas skema tokenisasi yang berbeda granularitasnya.

### 4.2 OOV rate (Out-of-Vocabulary)

Whitespace dan regex word-level punya OOV rate tinggi (22–28%) karena corpus kecil (±2.000 kata) menghasilkan banyak kata yang hanya muncul sekali di seluruh teks — begitu masuk ke test split, kata tersebut otomatis jadi "kata asing" bagi model yang dilatih dari train split. Character-level dan subword punya OOV 0% karena unit dasarnya (huruf, atau pecahan subword umum) hampir pasti sudah pernah dilihat saat training, walau kombinasinya baru.

Ini adalah trade-off klasik: **granularitas kecil (karakter/subword) → OOV rendah tapi makna per-token rendah**, sedangkan **granularitas besar (kata) → makna per-token tinggi tapi OOV tinggi**, apalagi pada corpus yang sekecil ini.

### 4.3 Regex word-level vs whitespace

Regex word-level memisahkan tanda baca dari kata (`"otomatis,"` → `["otomatis", ","]`), sehingga jumlah token unik kata "murni" berkurang (694 vs 805) — banyak duplikasi token whitespace seperti `"otomatis."`, `"otomatis,"`, `"otomatis"` yang sebelumnya dihitung sebagai kata berbeda kini disatukan menjadi `"otomatis"`. Ini menurunkan OOV rate (22,2% vs 28,2%) dan perplexity (655 vs 769) sedikit lebih baik, karena model trigram tidak lagi "terpecah" oleh variasi tanda baca yang menempel pada kata yang sama.

### 4.4 Subword (BPE) sebagai jalan tengah

BPE menghasilkan vocab berukuran 174 — jauh lebih kecil dari word-level (694–805) tapi jauh lebih besar dari karakter (46). Perplexity-nya (102,58) berada di antara keduanya, dan hasil generasinya jauh lebih bermakna dibanding character-level murni karena BPE belajar menggabungkan pecahan karakter yang sering muncul bersama menjadi unit subword (misalnya imbuhan dan akar kata bahasa Indonesia seperti `meng-`, `-kan`, `-nya`). Ini menjelaskan mengapa BPE banyak dipakai pada model bahasa modern: ia mengurangi masalah OOV tanpa kehilangan terlalu banyak makna semantik per token, sekaligus menjaga ukuran vocab tetap terkendali.

### 4.5 Pengaruh ukuran corpus

Corpus 2.000 kata tergolong **sangat kecil** untuk standar pelatihan model bahasa. Konsekuensinya:
- Trigram model menghasilkan banyak context (w1, w2) yang hanya punya 1 kemungkinan kelanjutan di data train → model cenderung overfit dan mengulang pola kalimat asli (terlihat dari contoh generasi whitespace/regex yang terasa seperti "menempel" potongan kalimat asli corpus).
- Perplexity pada test set word-level/regex relatif tinggi karena Laplace smoothing membagi probabilitas rata ke seluruh vocab (yang lumayan besar dibanding jumlah data), sehingga kata-kata baru sangat "dihukum" secara probabilistik.

Dengan corpus yang lebih besar (puluhan ribu hingga jutaan kata), OOV rate pada whitespace/regex akan turun signifikan dan perplexity-nya akan jauh lebih masuk akal, karena distribusi kata punya kesempatan lebih banyak untuk "dipelajari" berulang.

### 4.6 Ringkasan trade-off

| Aspek | Whitespace | Regex word | Character | Subword (BPE) |
|---|---|---|---|---|
| Makna semantik per token | Tinggi (tapi noise tanda baca) | Tinggi (bersih) | Sangat rendah | Menengah |
| OOV pada corpus kecil | Tinggi | Tinggi | Tidak ada | Tidak ada |
| Ukuran vocab | Besar | Besar | Sangat kecil | Menengah |
| Perplexity (angka mentah) | Tinggi | Tinggi | Sangat rendah (menyesatkan) | Menengah |
| Kualitas generasi teks | Cukup bermakna | Cukup bermakna, lebih bersih | Tidak bermakna | Cukup bermakna, kadang artefak subword |
| Cocok untuk corpus kecil? | Kurang ideal | Lebih baik dari whitespace | Tidak praktis untuk makna | **Paling seimbang** |

## 5. Kesimpulan

1. Tokenisasi regex word-level memberi hasil sedikit lebih baik daripada whitespace polos karena memisahkan tanda baca, mengurangi duplikasi semu pada vocab.
2. Character-level menghasilkan perplexity rendah secara angka tetapi **tidak bisa dijadikan ukuran kualitas model** karena unit token-nya terlalu kecil untuk membawa makna — generasi teksnya pun tidak gramatikal.
3. Subword (BPE) menawarkan kompromi terbaik antara ukuran vocab, OOV rate, dan kualitas generasi pada corpus berukuran kecil seperti ini — ini sejalan dengan alasan model bahasa modern (GPT, BERT, dll.) menggunakan subword tokenization, bukan whitespace atau character-level murni.
4. Ukuran corpus (2.000 kata) adalah faktor pembatas utama dari kualitas model trigram ini secara keseluruhan; untuk hasil yang lebih representatif, corpus perlu diperbesar secara signifikan.
