# Panduan desain web operator YOLO

**Pemilik:** Product/UX Designer. **Pelaksana:** Frontend Engineer. **Reviewer:** operator pilot untuk kegunaan, ML Engineer untuk representasi citra/label, QA untuk aksesibilitas dan regresi. Panduan ini menjadi titik awal fase 0. Perubahan visual berikutnya harus menjawab tugas operator dalam [PRD](PRD-refaktor-web.md).

## Layar dan tindakan utama

| Layar | Susunan dan tindakan | Kondisi yang harus dirancang |
|---|---|---|
| Proyek dan riwayat | Pemilih proyek di navigasi. Tabel run memuat proyek/stage, ID, waktu dan status. Klik baris atau tautan dengan keyboard untuk membuka detail. | Proyek baru mendapat aksi mulai training. Bedakan daftar kosong, filter tanpa hasil, dan koneksi gagal. |
| Impor/Reformat | Pilih folder server atau ZIP. Tampilkan progres byte, lalu ringkasan kelas/split dan sampel berlabel sebelum tombol publikasi. | Unggahan terputus menawarkan lanjut. Anotasi gagal menunjuk file, objek, dan perbaikannya. |
| Training | Pilih stage, dataset, task dan bobot sebelum augmentasi. Setelah preview, ringkasan menunjukkan sumber data, checkpoint, selisih resep, parameter dan auto-tune. | Tunjukkan alasan saat konfigurasi belum valid. Kembali dari ringkasan memulihkan draf. |
| Detail run | Identitas proyek/stage/run di judul, status dan fase worker di atas log. Tampilkan checkpoint dan artefak yang tersedia. | Bedakan putus jaringan, stop diminta, worker berhenti setelah checkpoint, dan gagal. Saat operator membaca log lama, pertahankan posisi gulir. |
| Detect | Pilih checkpoint, folder citra, threshold dan tujuan. Perlihatkan ringkasan sebelum menjalankan. | Sukses menyediakan lokasi paket CVAT. Konflik tujuan menyediakan cara memilih folder lain. |

## Meja inspeksi augmentasi

Pada desktop, baris atas memuat dataset, sampel, seed dan aksi acak ulang. Area tengah membandingkan **Asli** dan **Hasil** pada zoom serta posisi yang sama. Panel kanan sekitar 320 px berisi preset, daftar efek, sakelar, probabilitas, dan parameter numerik. Jaga rasio aspek citra. Beri label kelas pada overlay dan tombol untuk menyembunyikannya. **Coba efek** dan **Coba resep** menjelaskan apakah probabilitas dipaksa atau mengikuti konfigurasi. Hasil Mosaic memperlihatkan identitas citra penyusunnya.

Saat dua citra terlalu kecil untuk membaca objek, ganti pasangan panel dengan pemilih Asli/Hasil pada viewport yang sama. Panel kontrol dapat dilipat. Pilihan gambar, seed, zoom, posisi inspeksi dan nilai draf bertahan. Selama render tampilkan status di dekat hasil. Saat render gagal atau parameter berubah, tandai gambar sebelumnya sebagai hasil draf lama. Tombol coba ulang memakai nilai terbaru.

## Token dan komponen awal

| Elemen | Arahan untuk implementasi pertama |
|---|---|
| Permukaan | Latar kerja abu muda `#F4F6F8`, panel putih, teks utama `#17212B`, teks sekunder `#475569`. Gunakan latar netral gelap di sekitar citra. Terapkan filter visual hanya ketika menjadi bagian resep. |
| Warna tindakan dan status | Biru `#1D4ED8` untuk aksi utama dan fokus. Hijau `#166534`, amber `#92400E`, merah `#B91C1C` untuk teks status pada permukaan terang. Sertakan label seperti “Selesai” atau “Gagal”. Warna kelas anotasi konsisten pada gambar asli/hasil dan terpisah dari warna status. |
| Tipografi dan ruang | Gunakan Inter lokal bila tersedia, dengan fallback sans-serif sistem. Gunakan monospace untuk log, seed dan ID. Teks isi 16 px, kontrol padat 14 px, judul 20–24 px. Gunakan jarak 4/8/12/16/24/32 px. Sisakan ruang terutama untuk citra, tabel dan pesan validasi. |
| Implementasi | CSS custom properties mengikuti urutan nilai dasar → fungsi semantik → komponen, misalnya `--blue-700` → `--action-primary` → `--button-primary-bg`. Komponen awal meliputi tabel run, status job, input angka/rentang, pemilih aset, pembanding citra, sakelar overlay, progres upload dan log. |

## Alat, serah terima dan bukti

1. **Product/UX** menggunakan `ui-ux-pro-max` untuk meninjau hierarki, formulir, navigasi dan aksesibilitas. Gunakan `design-system` untuk spesifikasi token dan state. Serahkan alur klik, susunan layar dan contoh sukses/gagal kepada Frontend pada fase 0. Prototipe bisa dibuat di browser menggunakan fixture proyek. File Figma bersifat opsional.
2. **Frontend** menerapkan komponen dengan React, TypeScript, HTML semantik, CSS dan overlay SVG 2D. Gunakan `ui-styling` untuk pola interaksi yang cocok. Gunakan `animate` ketika transisi membantu operator membaca perubahan. Hormati reduced motion. Skill Three.js dan React Three Fiber digunakan jika ada kebutuhan inspeksi spasial 3D yang disetujui.
3. **Frontend dan QA** menguji keyboard, urutan fokus, nama kontrol, kontras teks normal minimal 4,5:1, serta pembesaran browser 200%. Siapkan fixture berisi citra malam, pelat kecil, sampel kosong dan log gagal. Rekam tampilan desktop dan sempit dengan Playwright. Tangkapan layar memakai seed tetap agar dua hasil dapat dibandingkan.
4. **Uji operator sebelum integrasi launch:** pilih preset malam, paksa motion blur pada satu pelat, bandingkan dua nilai dengan zoom terkunci, lalu kembali ke simulasi resep dan periksa selisih draf. Alur lulus bila operator dapat menjelaskan efek yang akan dipakai trainer tanpa meninggalkan layar. Setiap elemen dekoratif harus memberi ruang pada citra atau kontrol jika keduanya berebut tempat.
