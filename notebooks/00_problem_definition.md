# Definisi Masalah

## 1. Latar belakang

Menjelang Lebaran dan setelah THR cair, belanja di Indonesia melonjak. Pasar Kelapa Dua di Tangerang adalah salah satu contoh yang menginspirasi proyek ini. Toko yang salah memperkirakan lonjakan rugi dua kali: stok kosong saat ramai, atau barang menumpuk dan rusak setelahnya.

Proyek ini mempelajari pola serupa pada data publik **Corporación Favorita**, jaringan supermarket di Ekuador. Lebaran dan Pasar Kelapa Dua adalah **inspirasi, bukan hasil**: semua angka di proyek ini berasal dari Ekuador dan tidak otomatis berlaku untuk Indonesia.

## 2. Pertanyaan yang dijawab

1. Apakah penjualan naik saat hari raya dan hari gajian? Berapa persen?
2. Kategori produk apa yang paling terpengaruh, dan mana yang tidak?
3. Seberapa akurat penjualan 16 hari ke depan bisa diprediksi, dibanding tebakan sederhana "sama seperti minggu lalu"?

## 3. Bentuk masalah

- **Yang diprediksi:** penjualan harian per toko dan kategori produk (54 toko, 33 kategori).
- **Jangka waktu:** 16 hari sekaligus, dari satu titik waktu.
- **Yang boleh dipakai:** hanya informasi yang sudah diketahui saat prediksi dibuat.

| Informasi | Perlakuan |
|---|---|
| Penjualan, jumlah transaksi, harga minyak | Hanya nilai sebelum hari pertama yang diprediksi |
| Hari raya, hari gajian, nama hari | Boleh untuk hari depan, karena kalender sudah diketahui |
| Jumlah produk promosi | Boleh untuk hari depan, dengan asumsi promosi sudah dijadwalkan toko |

## 4. Ukuran keberhasilan

- **RMSLE** (utama): kesalahan relatif, sehingga kategori kecil dan besar sama-sama diperhitungkan.
- **WAPE**: total selisih dibagi total penjualan, lebih mudah dibaca oleh orang bisnis.
- **Bias**: apakah prediksi cenderung terlalu tinggi atau terlalu rendah.

Model dianggap berguna hanya jika mengalahkan baseline "minggu lalu". Jika tidak, hasilnya tetap dilaporkan apa adanya.

## 5. Cara menguji

Data tidak diacak. Model dipilih memakai empat jendela 16 hari yang berurutan (28 Mei s.d. 30 Juli 2017), lalu diuji pada 16 hari terakhir (31 Juli s.d. 15 Agustus 2017). Rencananya data uji dibuka satu kali; kenyataannya empat kali, sekali untuk tiap versi model. Alasannya dijelaskan di [05_evaluation.ipynb](05_evaluation.ipynb).

## 6. Batasan yang sudah diketahui

- Gempa 16 April 2016 mengubah pola belanja, sehingga periodenya dipisahkan.
- 1 Januari tidak dipakai untuk melatih model, karena hampir semua toko tutup. Prediksi untuk tanggal itu tidak berlaku.
- Efek yang diukur adalah hubungan setelah memperhitungkan faktor lain, bukan bukti sebab-akibat dari sebuah eksperimen.
