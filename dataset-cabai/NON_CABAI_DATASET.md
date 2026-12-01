# Menyiapkan kelas Bukan Cabai

Letakkan foto objek yang bukan tanaman cabai di folder kelas `Bukan Cabai` pada masing-masing split:

- `dataset_cabai_unified/train/Bukan Cabai`: gambar untuk belajar
- `dataset_cabai_unified/val/Bukan Cabai`: gambar untuk memantau pelatihan
- `dataset_cabai_unified/test/Bukan Cabai`: gambar berbeda untuk evaluasi akhir

Gunakan beragam objek: daun tanaman lain (termasuk pandan), buah merah/hijau/kuning, bunga, tangan, tanah, dan latar tanpa tanaman. Foto harus berasal dari sumber dan kondisi berbeda. Hindari menyalin foto yang sama atau versi crop-nya ke split yang berbeda.

Saat ini ada 35 foto negatif yang sudah disiapkan (24 train, 5 val, 6 test). Ini baru cukup untuk uji coba alur, belum cukup untuk mengukur pengenalan non-cabai dengan andal. Target awal yang lebih berguna adalah setidaknya 200 foto berbeda secara keseluruhan, lalu tambah bertahap menuju ratusan foto lapangan. Seimbangkan jumlahnya dengan kelas cabai dan variasikan spesies, latar, jarak, pencahayaan, serta sudut. Utamakan foto kamera langsung karena sebagian foto Commons berlatar rapi atau berupa close-up.

Daftar pembagian foto tersedia di `NON_CABAI_SPLIT.csv`. Kredit dan lisensi untuk foto Commons dicatat di `NON_CABAI_ATTRIBUTION.csv`.

Setelah menambah contoh yang cukup, jalankan `train_unified.py` untuk menghasilkan model 11 kelas. Model lama 10 kelas tidak dapat mengenali kelas baru sampai pelatihan ulang selesai.
