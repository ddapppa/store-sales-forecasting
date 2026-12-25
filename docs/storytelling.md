# Cerita Proyek: Gajian, Hari Raya, dan Penjualan 16 Hari ke Depan

## 1. Awalnya

Menjelang Lebaran dan setelah THR cair, belanja di sekitar kita melonjak. Pertanyaannya sederhana: seberapa besar sebenarnya lonjakan itu, dan bisakah toko memperkirakannya?

Data toko Indonesia yang terbuka sulit didapat, jadi saya memakai data supermarket Favorita di Ekuador sebagai studi kasus. Lebaran adalah inspirasinya, bukan hasilnya. Semua angka di sini menggambarkan Ekuador.

## 2. Yang ditemukan

- **Gajian menaikkan penjualan sekitar 8%** selama tiga hari. Puncaknya sehari setelah gajian (+17% dibanding sepuluh hari setelah gajian), bukan pada harinya.
- **Hari libur nasional menaikkan penjualan 11%, dan menjelang Natal 22%.**
- **Menjelang libur biasa, penjualan justru turun sekitar 4%.** Dugaan awal saya salah: tidak semua hari raya memicu belanja persiapan seperti Lebaran.

## 3. Keputusan yang paling penting

### Menguji fitur pada situasi yang tepat

Saat fitur hari raya dibuang, hasil validasi malah membaik. Kesimpulan cepatnya: fitur itu tidak berguna. Ternyata keempat jendela validasi tidak memuat satu pun hari libur nasional, jadi pertanyaannya belum terjawab.

Saat diuji pada jendela yang memuat hari raya, terungkap masalah yang lebih besar: penjualan hari libur diprediksi sekitar 80% terlalu rendah. Model belajar dari 1 Januari, saat hampir semua toko tutup, lalu menganggap hari libur berarti penjualan nol. Kesalahan ini diperbaiki sebelum data uji dibuka.

### Jujur soal data uji yang dibuka empat kali

Versi pertama terpilih dari validasi, lalu diuji: XGBoost dengan RMSLE 0,412. Pada ujian itu CatBoost ternyata sedikit lebih baik, tetapi pilihannya tidak saya ganti, karena data uji hanya berguna jika tidak ikut menentukan pilihan.

Setelah itu model saya perbaiki tiga kali, dan tiap versi diuji sekali: 0,391 untuk versi kedua, 0,388 untuk versi ketiga, dan 0,386 untuk versi keempat. Semua pilihan dibuat dari data validasi. Namun karena data uji sudah pernah dilihat, hasil terakhir mungkin sedikit terlalu optimistis. Hasil keempat versi saya laporkan apa adanya.

### Data terbaru lebih penting daripada model baru

Versi pertama berhenti belajar 16 hari sebelum prediksi dimulai. Dengan memakai data sampai hari terakhir dan memberi bobot lebih besar pada data baru, kesalahan validasi turun lebih banyak daripada saat menambah model lain.

### Cara pandang yang berbeda lebih berguna daripada model yang lebih besar

Menyetel model dan menambah pohon hampir tidak menurunkan kesalahan lagi. Yang membantu adalah merata-ratakan dua model yang bekerja dengan cara berbeda: LightGBM yang menebak tiap toko dan kategori sendiri-sendiri, dan jaringan saraf (*neural network*) kecil yang menebak 33 kategori satu toko sekaligus.

Percobaan jaringan saraf saya yang pertama gagal: tambahannya di bawah 0,001 RMSLE. Bedanya bukan pada ukuran jaringannya, melainkan pada cara datanya disajikan. Begitu satu contoh latihan berisi seluruh kategori di satu toko, jaringan kecil pun menyamai LightGBM. Gagasan itu saya pelajari dari notebook peserta lain di lomba yang sama (Rouaa Naim).

Versi keempat juga lebih sederhana: dua model lama dibuang, tetapi hasil validasinya lebih baik.

### Mencari orang yang punya masalah sama

Peserta lain di lomba yang sama, Marvin O, menulis bahwa skornya bagus saat diuji sendiri tetapi jauh lebih buruk di Kaggle. Salah satu petunjuk di catatannya adalah tanggal 16 Agustus 2017, hari pertama yang harus diprediksi. Saya periksa datanya, dan ternyata jadwal promosi hari itu salah isi: semua toko tercatat berpromosi besar-besaran, padahal sehari-hari toko kecil dan toko besar sangat berbeda.

Tidak satu pun skor pengujian bisa memperingatkan saya, karena hari seperti itu tidak ada di periode validasi maupun periode uji. Saat satu hari Rabu saya rusak dengan cara yang sama, kesalahan LightGBM hari itu melonjak dari 0,380 ke 0,686. Setelah jadwalnya diperbaiki otomatis, kesalahannya turun lagi ke 0,398.

### Tahu kapan harus berhenti

Seberapa rendah kesalahan bisa turun? Saya menguji batasnya dengan "contekan": prediksi dikoreksi memakai rata-rata sebenarnya untuk tiap kategori per hari, tiap toko per hari, dan tiap pasangan toko dan kategori. Dengan 3.174 jawaban bocoran itu pun, RMSLE hanya turun dari 0,386 ke 0,327. Sisanya adalah naik turun harian yang hampir tidak bisa dijelaskan oleh data ini.

### Curiga pada angka yang terlalu bagus

Penjualan minuman keras menjelang libur sempat tampak naik 95%. Setelah diperiksa, kategori itu tidak dijual hampir setiap hari Minggu sampai Mei 2016. Setelah hari-hari itu dikeluarkan, efeknya menjadi 28%.

## 4. Hasil

| | Meleset dari volume penjualan (WAPE) |
|---|---|
| Tebakan "sama seperti minggu lalu" | 20,7% |
| Rata-rata 4 minggu | 17,6% |
| **Gabungan LightGBM dan jaringan saraf** | **12,9%** |

## 5. Yang belum selesai

Total prediksi 16 harinya hampir tepat (+0,4%), tetapi periode gajian akhir Juli masih 8-11% terlalu rendah, sedikit lebih buruk daripada versi ketiga. Ujiannya juga baru satu jendela di bulan Agustus. Langkah berikutnya yang paling berharga adalah menguji di bulan Desember dan memperbaiki prediksi di sekitar hari gajian.
