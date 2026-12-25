# Cerita Proyek: Gajian, Hari Raya, dan Penjualan 16 Hari ke Depan

## 1. Awalnya

Menjelang Lebaran dan setelah THR cair, belanja di sekitar kita melonjak. Pertanyaannya sederhana: seberapa besar sebenarnya lonjakan itu, dan bisakah toko memperkirakannya?

Data toko Indonesia yang terbuka sulit didapat, jadi saya memakai data supermarket Favorita di Ekuador sebagai studi kasus. Lebaran adalah inspirasinya, bukan hasilnya. Semua angka di sini menggambarkan Ekuador.

## 2. Yang ditemukan

- **Gajian menaikkan penjualan sekitar 8%** selama tiga hari. Puncaknya sehari setelah gajian (+17%), bukan pada harinya.
- **Hari libur nasional menaikkan penjualan 11%, dan menjelang Natal 22%.**
- **Menjelang libur biasa, penjualan justru turun sekitar 4%.** Dugaan awal saya salah: tidak semua hari raya memicu belanja persiapan seperti Lebaran.

## 3. Keputusan yang paling penting

### Menguji fitur pada situasi yang tepat

Saat fitur hari raya dibuang, hasil validasi malah membaik. Kesimpulan cepatnya: fitur itu tidak berguna. Ternyata keempat jendela validasi tidak memuat satu pun hari libur nasional, jadi pertanyaannya belum terjawab.

Saat diuji pada jendela yang memuat hari raya, terungkap masalah yang lebih besar: penjualan hari libur diprediksi sekitar 80% terlalu rendah. Model belajar dari 1 Januari, saat hampir semua toko tutup, lalu menganggap hari libur berarti penjualan nol. Kesalahan ini diperbaiki sebelum data uji dibuka.

### Jujur soal data uji yang dibuka tiga kali

Versi pertama terpilih dari validasi, lalu diuji: XGBoost dengan RMSLE 0,412. Pada ujian itu CatBoost ternyata sedikit lebih baik, tetapi pilihannya tidak saya ganti, karena data uji hanya berguna jika tidak ikut menentukan pilihan.

Setelah itu model saya perbaiki dua kali, dan tiap versi diuji sekali: 0,391 untuk versi kedua dan 0,388 untuk versi ketiga. Semua pilihan dibuat dari data validasi. Namun karena data uji sudah pernah dilihat, hasil terakhir mungkin sedikit terlalu optimistis. Hasil ketiga versi saya laporkan, termasuk bahwa versi ketiga lebih baik di RMSLE tetapi sedikit lebih buruk di WAPE (13,4%, sebelumnya 13,2%).

### Data terbaru lebih penting daripada model baru

Versi pertama berhenti belajar 16 hari sebelum prediksi dimulai. Dengan memakai data sampai hari terakhir dan memberi bobot lebih besar pada data baru, kesalahan validasi turun lebih banyak daripada saat menambah model lain.

### Cara pandang yang berbeda lebih berguna daripada model yang lebih besar

Menyetel model dan menambah pohon hampir tidak menurunkan kesalahan lagi. Yang membantu adalah merata-ratakan tiga model yang bekerja dengan cara berbeda: satu untuk semua kategori, satu khusus per kategori, dan satu yang menebak sehari demi sehari. Kesalahan mereka tidak jatuh di tempat yang sama, sehingga sebagian saling meniadakan.

Jaringan saraf (*neural network*) juga saya coba. Tambahannya di bawah 0,001 RMSLE, jadi tidak saya pakai: proyeknya menjadi lebih berat tanpa manfaat yang berarti.

### Tahu kapan harus berhenti

Seberapa rendah kesalahan bisa turun? Saya menguji batasnya dengan "contekan": prediksi dikoreksi memakai rata-rata sebenarnya untuk tiap kategori per hari, tiap toko per hari, dan tiap pasangan toko dan kategori. Dengan 3.174 jawaban bocoran itu pun, RMSLE hanya turun dari 0,388 ke 0,329. Sisanya adalah naik turun harian yang hampir tidak bisa dijelaskan oleh data ini.

### Curiga pada angka yang terlalu bagus

Penjualan minuman keras menjelang libur sempat tampak naik 95%. Setelah diperiksa, kategori itu tidak dijual hampir setiap hari Minggu sampai Mei 2016. Setelah hari-hari itu dikeluarkan, efeknya menjadi 28%.

## 4. Hasil

| | Meleset dari volume penjualan (WAPE) |
|---|---|
| Tebakan "sama seperti minggu lalu" | 20,7% |
| Rata-rata 4 minggu | 17,6% |
| **Gabungan tiga model** | **13,4%** |

## 5. Yang belum selesai

Model masih 6-8% terlalu rendah pada periode gajian akhir Juli, dan ujiannya baru satu jendela di bulan Agustus. Langkah berikutnya yang paling berharga adalah menguji di bulan Desember dan memperbaiki prediksi di sekitar hari gajian.
