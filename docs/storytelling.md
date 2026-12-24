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

### Tidak mengganti model setelah melihat jawaban ujian

XGBoost terpilih dari validasi. Pada data uji, CatBoost ternyata lebih baik menurut RMSLE (0,400 berbanding 0,412). Saya tetap melaporkan XGBoost sebagai model terpilih. Data uji hanya berguna jika tidak ikut menentukan pilihan.

### Curiga pada angka yang terlalu bagus

Penjualan minuman keras menjelang libur sempat tampak naik 95%. Setelah diperiksa, kategori itu tidak dijual hampir setiap hari Minggu sampai Mei 2016. Setelah hari-hari itu dikeluarkan, efeknya menjadi 28%.

## 4. Hasil

| | Meleset dari volume penjualan (WAPE) |
|---|---|
| Tebakan "sama seperti minggu lalu" | 20,7% |
| Rata-rata 4 minggu | 17,6% |
| **XGBoost** | **13,7%** |

## 5. Yang belum selesai

Model masih 10-12% terlalu rendah pada periode gajian akhir Juli, dan ujiannya baru satu jendela di bulan Agustus. Langkah berikutnya yang paling berharga adalah menguji di bulan Desember dan memperbaiki prediksi di sekitar hari gajian.
