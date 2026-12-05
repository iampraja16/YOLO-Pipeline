# Panduan desain web operator YOLO

**Pemilik:** Product/UX Designer. **Pelaksana:** Frontend Engineer. **Reviewer:** operator pilot untuk kegunaan, ML Engineer untuk representasi citra/label, QA untuk aksesibilitas dan regresi. Panduan ini menjadi titik awal fase 0. Perubahan visual berikutnya harus menjawab tugas operator dalam [PRD](PRD-refaktor-web.md).

## Layar dan tindakan utama

| Layar | Susunan dan tindakan | Kondisi yang harus dirancang |
|---|---|---|
| Proyek dan riwayat | Filter proyek dan status berada di atas tabel. Tabel memuat identitas lengkap run, proyek/stage, jenis, status, dan waktu. Daftar dimuat ulang setiap 5 detik selama tab terlihat. Pada layar sempit, baris menjadi kartu bertingkat. Tautan run dapat dibuka dengan keyboard. | Proyek baru mendapat aksi mulai training. Bedakan daftar kosong, filter tanpa hasil, dan koneksi gagal. |
| Impor/Reformat | Pilih folder server atau ZIP. Tampilkan progres byte, lalu ringkasan kelas/split dan sampel berlabel sebelum tombol publikasi. | Unggahan terputus menawarkan lanjut. Anotasi gagal menunjuk file, objek, dan perbaikannya. |
| Training | Pilih stage, dataset, task dan bobot sebelum augmentasi. Setelah preview, ringkasan menunjukkan sumber data, checkpoint, selisih resep, parameter dan auto-tune. | Tunjukkan alasan saat konfigurasi belum valid. Kembali dari ringkasan memulihkan draf. |
| Detail run | Identitas lengkap dan status berada di atas panel log hijau gelap. Kolom pendamping menampilkan artefak, parameter, progres epoch, dan metrik yang tersedia. Training deteksi yang selesai dengan checkpoint terbaik dapat langsung dibuka di Detect. | Bedakan putus jaringan, stop diminta, worker berhenti setelah checkpoint, dan gagal. Saat operator membaca log lama, pertahankan posisi gulir. |
| Detect | Pilih checkpoint, folder citra, threshold dan tujuan. Perlihatkan ringkasan sebelum menjalankan. | Sukses menyediakan lokasi paket CVAT. Konflik tujuan menyediakan cara memilih folder lain. |

Training dan Detect berbagi satu halaman dengan pilihan mode dan proyek. Ringkasan mengikuti perubahan formulir dan menjadi tempat memeriksa input sebelum menjalankan. Pengaturan lanjutan muncul saat diperlukan. Semua layar memakai sidebar yang menandai lokasi aktif. Pada layar sempit, navigasi berpindah ke atas dan tautan dapat membungkus. Ikon mendampingi label pada aksi utama. Motion singkat menegaskan perubahan panel atau hasil dan mengikuti reduced motion.

Implementasi memakai [referensi Stitch](stitch_yolo_pipeline_ui_console/stitch_yolo_pipeline_ui_console/yolo_pipeline_design_system.md) untuk palet, ukuran sidebar 232 px, susunan desktop 1440 px, dan tata letak ponsel 375 px. Inter dan JetBrains Mono disajikan dari aplikasi. Gunakan status worker dari pemeriksaan kesehatan. Tampilkan progres, metrik, dan ruang penyimpanan ketika server menyediakan nilainya.

## Meja inspeksi augmentasi

Masuk lewat **Augmentasi** di navigasi atau langsung dari dataset yang baru terbit. Gabungkan pemilihan gambar, konfigurasi dan perbandingan dalam satu layar. Tempatkan ikon pada tindakan yang sering dipakai seperti overlay, zoom, pengacakan, dan reset. Nama aksesibel serta tooltip memberi arti pada ikon. Gunakan label terlihat untuk tindakan seperti menyimpan preset dan memilih dataset.

Pada desktop, baris atas memuat dataset, sampel, seed dan aksi acak ulang. Area tengah membandingkan **Asli** dan **Hasil** pada zoom serta posisi yang sama. Panel kanan sekitar 320 px berisi preset, daftar efek, sakelar, probabilitas, dan parameter numerik. Jaga rasio aspek citra. Beri label kelas pada overlay dan tombol untuk menyembunyikannya. **Coba efek** dan **Coba resep** menjelaskan apakah probabilitas dipaksa atau mengikuti konfigurasi. Hasil Mosaic memperlihatkan identitas citra penyusunnya.

Saat dua citra terlalu kecil untuk membaca objek, ganti pasangan panel dengan pemilih Asli/Hasil pada viewport yang sama. Panel kontrol dapat dilipat. Pilihan gambar, seed, zoom, posisi inspeksi dan nilai draf bertahan. Selama render tampilkan status di dekat hasil. Saat render gagal atau parameter berubah, tandai gambar sebelumnya sebagai hasil draf lama. Tombol coba ulang memakai nilai terbaru.

## Token dan komponen

| Elemen | Arahan implementasi |
|---|---|
| Permukaan | Latar kerja hangat `#F5F5F0`, panel putih, teks utama `#162E29`, dan teks sekunder `#536660`. Sidebar dan log memakai hijau gelap. Gunakan latar netral gelap di sekitar citra. Terapkan filter visual hanya ketika menjadi bagian resep. |
| Warna tindakan dan status | Teal `#13664E` menandai aksi utama dan fokus pada permukaan terang. Hijau, amber, dan merah memberi isyarat status bersama label seperti “Selesai” atau “Gagal”. Warna kelas anotasi konsisten pada gambar asli/hasil dan terpisah dari warna status. |
| Tipografi dan ruang | Gunakan Inter untuk UI dan JetBrains Mono untuk log, seed, dan ID, dengan fallback sistem sesuai jenis font. Judul utama berukuran 28 px di desktop dan 24 px di ponsel. Gunakan jarak 4/8/12/16/24/32 px. |
| Implementasi | CSS custom properties mengikuti urutan nilai dasar → fungsi semantik → komponen, misalnya `--teal-700` → `--accent` → `--button-bg` pada aksi utama. Komponen bersama meliputi panel, tabel run, status job, kontrol formulir, progres upload dan log. |

Referensi komposisi memakai grid dan hierarki judul dari [PatternFly Dashboard Layout](https://pf3.patternfly.org/v3/pattern-library/dashboard/dashboard-layout/) serta penempatan filter daftar dari [Carbon Data Table](https://www.carbondesignsystem.com/building-blocks/core/components/data-table/guidelines).

## Alat, serah terima dan bukti

1. **Product/UX** menggunakan `ui-ux-pro-max` untuk meninjau hierarki, formulir, navigasi dan aksesibilitas. Gunakan `design-system` untuk spesifikasi token dan state. Serahkan alur klik, susunan layar dan contoh sukses/gagal kepada Frontend pada fase 0. Prototipe bisa dibuat di browser menggunakan fixture proyek. File Figma bersifat opsional.
2. **Frontend** menerapkan komponen dengan React, TypeScript, HTML semantik, CSS dan overlay SVG 2D. Gunakan `ui-styling` untuk pola interaksi yang cocok. Gunakan `animate` ketika transisi membantu operator membaca perubahan. Hormati reduced motion. Skill Three.js dan React Three Fiber digunakan jika ada kebutuhan inspeksi spasial 3D yang disetujui.
3. **Frontend dan QA** menguji keyboard, urutan fokus, nama kontrol, kontras teks normal minimal 4,5:1, serta pembesaran browser 200%. Siapkan fixture berisi citra malam, pelat kecil, sampel kosong dan log gagal. Rekam tampilan desktop dan sempit dengan Playwright. Tangkapan layar memakai seed tetap agar dua hasil dapat dibandingkan.
4. **Uji operator sebelum integrasi launch:** pilih preset malam, paksa motion blur pada satu pelat, bandingkan dua nilai dengan zoom terkunci, lalu kembali ke simulasi resep dan periksa selisih draf. Alur lulus bila operator dapat menjelaskan efek yang akan dipakai trainer tanpa meninggalkan layar. Setiap elemen dekoratif harus memberi ruang pada citra atau kontrol jika keduanya berebut tempat.
