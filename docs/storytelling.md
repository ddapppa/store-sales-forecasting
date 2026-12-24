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

### Jujur soal data uji yang dibuka dua kali

Versi pertama terpilih dari validasi, lalu diuji: XGBoost dengan RMSLE 0,412. Pada ujian itu CatBoost ternyata sedikit lebih baik, tetapi pilihannya tidak saya ganti, karena data uji hanya berguna jika tidak ikut menentukan pilihan.

Setelah itu data latih dan fiturnya saya perbaiki, dengan semua pilihan dibuat dari validasi. Versi kedua diuji sekali lagi: RMSLE 0,391. Karena data uji sudah pernah dilihat, hasil kedua mungkin sedikit terlalu optimistis. Kedua hasilnya saya laporkan.

### Data terbaru lebih penting daripada model baru

Versi pertama berhenti belajar 16 hari sebelum prediksi dimulai. Dengan memakai data sampai hari terakhir dan memberi bobot lebih besar pada data baru, kesalahan validasi turun lebih banyak daripada saat menambah model lain.

### Curiga pada angka yang terlalu bagus

Penjualan minuman keras menjelang libur sempat tampak naik 95%. Setelah diperiksa, kategori itu tidak dijual hampir setiap hari Minggu sampai Mei 2016. Setelah hari-hari itu dikeluarkan, efeknya menjadi 28%.

## 4. Hasil

| | Meleset dari volume penjualan (WAPE) |
|---|---|
| Tebakan "sama seperti minggu lalu" | 20,7% |
| Rata-rata 4 minggu | 17,6% |
| **Gabungan dua XGBoost** | **13,2%** |

## 5. Yang belum selesai

Model masih 5-11% terlalu rendah pada periode gajian akhir Juli, dan ujiannya baru satu jendela di bulan Agustus. Langkah berikutnya yang paling berharga adalah menguji di bulan Desember dan memperbaiki prediksi di sekitar hari gajian.
