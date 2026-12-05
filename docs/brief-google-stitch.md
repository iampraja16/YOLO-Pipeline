# Brief Google Stitch · YOLO Pipeline

## Instruksi desain

Rancang mockup UI web fidelitas tinggi untuk **YOLO Pipeline**, aplikasi internal tim computer vision yang bekerja dengan worker Linux on-prem. Operator menyiapkan dataset beranotasi, menguji augmentasi pada gambar, menjalankan training YOLO, lalu memakai checkpoint untuk menghasilkan pra-anotasi CVAT. Gunakan Bahasa Indonesia untuk UI. Pertahankan istilah yang dikenal operator seperti dataset, run, checkpoint, fine-tune, Detect, dan preset.

Buat satu sistem visual yang konsisten untuk enam layar desktop pada referensi lebar **1440 px**. Buat versi **375 px** untuk Riwayat run, Studio augmentasi, dan Detail run. Tampilkan varian state sebagai frame terpisah agar setiap frame memperlihatkan satu kondisi operasional. Jika perlu merancang dalam beberapa tahap, mulai dari **Studio augmentasi**, **Riwayat run**, dan **Detail run**, lalu gunakan komponen yang sama untuk layar lain. Keluaran utama berupa desain layar yang bisa diinspeksi dan dijadikan referensi slicing React. Sertakan contoh komponen dan koneksi antarframe jika tersedia.

## Arah visual

Gunakan gaya **konsol operasional minimalis** dengan permukaan terang yang hangat, sidebar hijau gelap, dan aksen teal. Utamakan grid yang teratur, batas panel tipis, hierarki tipografi yang tegas, dan jarak yang cukup untuk memindai data. Citra dataset dan anotasi menjadi fokus visual di layar inspeksi. Di layar lainnya, tabel, formulir, atau log menjadi fokus. Isi layar dengan label, informasi, atau aksi yang membantu tugas operator.

| Elemen | Arahan desain |
|---|---|
| Kanvas dan panel | Kanvas `#F5F5F0`, panel `#FFFFFF`, garis pemisah `#DBE2DC`. Gunakan pemisah ringan dan bayangan halus pada dialog. Radius panel 8–12 px sebagai referensi mockup. |
| Teks | `#162E29` untuk teks utama dan `#536660` untuk teks sekunder. Inter lokal atau sans-serif sistem. Judul halaman 28–32 px, isi 16 px, kontrol dan tabel padat 14 px. Pakai monospace untuk log, seed, ID dan nama file teknis. |
| Navigasi dan log | Hijau gelap `#102923`. Navigasi aktif memiliki latar dan label yang jelas. Gunakan viewport citra gelap netral agar sorotan overlay mudah dibaca. |
| Aksi | Teal `#13664E` untuk aksi utama dan fokus pada permukaan terang. Gunakan tombol sekunder berbingkai dan tombol teks untuk tindakan pendamping. Utamakan satu aksi per langkah. |
| Status | Gunakan teks dan ikon konsisten dengan tint lembut. Contoh pasangan latar/teks untuk sukses `#EAF7ED`/`#166534`, perhatian `#FFF4DF`/`#92400E`, dan gagal `#FFF0EF`/`#B91C1C`. Gunakan palet kelas anotasi tersendiri dan konsisten antara gambar asli dan hasil. |
| Grid dan ruang | Skala 4/8/12/16/24/32 px. Referensi sidebar desktop 224–240 px, padding konten 24–32 px, panel resep sekitar 320 px. Angka ini menjadi titik awal eksplorasi komposisi. |

Sediakan shell dengan nama produk dan empat tujuan. Gunakan **Riwayat run**, **Dataset**, **Augmentasi**, dan **Training & Detect**. Letakkan pemilih proyek di toolbar atau formulir yang memerlukannya. Gunakan ikon garis sederhana bersama teks pada navigasi dan aksi utama. Pada layar sempit, pindahkan navigasi ke atas dengan tautan yang bisa membungkus. Pertahankan identitas run dan tindakan penting saat konten disusun ulang.

## Perjalanan operator

**Riwayat proyek → pilih data siap pakai atau impor → periksa anotasi → coba augmentasi → tinjau dan jalankan Training → pantau run → pakai checkpoint di Detect → unduh paket CVAT.** Operator meninjau pra-anotasi di CVAT. Ekspor yang sudah dikoreksi dapat masuk lagi melalui Impor. Operator juga bisa langsung membuka tautan run lama, memeriksa log setelah refresh, atau memilih checkpoint yang sudah ada untuk Detect.

Contoh data fiktif untuk menjaga kesinambungan antarframe:

| Entitas | Contoh |
|---|---|
| Proyek | `pelat-kendaraan` dan `pemantauan-lalu-lintas-koridor-timur` untuk menguji nama panjang |
| Dataset | `pelat-malam-v2`, satu kelas `pelat`, 960 gambar train dan 240 val |
| Sampel | `frame_0187.jpg`, foto lalu lintas malam dengan pelat kecil, serta satu varian citra background |
| Resep | `pelat-malam`, Motion blur dengan probabilitas 10% dan kernel 3–5, seed 42. Tambahkan contoh perubahan probabilitas ke 20% pada draf. |
| Run | `pelat-kendaraan/pretrain/run_001` selesai, `pelat-kendaraan/finetune/run_001` berjalan, dan run legacy `pemantauan-lalu-lintas-koridor-timur/run_001` terhenti |
| Detect | Folder citra terdaftar `koridor-timur-malam`, checkpoint `best.pt` dari run pretrain, confidence 0,25, dan nama hasil `koridor-timur-review` |

## 1. Riwayat run · `/`

Operator mulai dengan memilih proyek atau **Semua proyek**, lalu memindai job terakhir. Susun judul dan tombol **Jalankan job** di atas tabel. Letakkan filter proyek dekat tabel. Kolom utama mencakup run, proyek/stage, jenis job, status, dan waktu pembaruan. Sertakan navigasi halaman dengan jumlah hasil. Gunakan tautan run yang jelas dan bisa difokuskan. Dua `run_001` harus bisa dibedakan seketika dari proyek dan stage. Di layar sempit, susun setiap baris menjadi blok bertingkat dengan identitas dan status di bagian atas.

Frame tambahan mencakup proyek baru tanpa run dengan aksi **Mulai training**, filter tanpa hasil dengan aksi **Lihat semua proyek**, dan kegagalan memuat dengan **Coba lagi**. Sisakan ruang untuk run legacy tanpa stage serta riwayat utility Reformat.

## 2. Dataset dan impor · `/imports`

Operator memilih **Folder server** yang terdaftar atau **Unggah ZIP** dengan pemilih file. Kelompokkan sumber, format, task, dan persetujuan background di satu panel. Format dapat dideteksi otomatis atau dipilih ketika ambigu. Opsi mencakup CVAT YOLO 1.1, Ultralytics YOLO termasuk ekspor Roboflow dalam format YOLO, dan COCO Instances. Task `detect` memakai bounding box. Task `segment` memakai polygon yang dapat direpresentasikan oleh format tujuan.

1. **Transfer dan inspeksi.** Saat mengunggah, tampilkan progres berdasarkan byte yang diterima server dan total. Saat jaringan putus, tampilkan progres terakhir dan aksi **Lanjutkan unggahan**. Jika perlu memilih ulang ZIP setelah refresh, minta file yang sama. Pisahkan tahap transfer dari **Memeriksa dataset**, dengan indikator tanpa persentase saat ukuran pekerjaan belum diketahui.
2. **Hasil pemeriksaan.** Tampilkan format yang dikenali, task, ringkasan jumlah gambar/objek per split, pemetaan kelas, dan sampel citra dengan toggle anotasi. Pertahankan train/val/test yang valid. Untuk sumber tanpa split evaluasi, tampilkan pembagian train/val 80/20 dan seed yang digunakan. Bedakan gambar background yang disetujui dari label hilang atau rusak.
3. **Publikasi.** Setelah pemeriksaan lulus, operator memberi nama dataset lalu memilih **Terbitkan dataset**. Saat berhasil, tampilkan nama terbit dan tautan **Buka augmentasi** dengan dataset terpilih. Letakkan riwayat impor di bawah area kerja untuk kembali ke hasil inspeksi.

Desain satu varian pemeriksaan gagal yang menunjuk file dan objek, misalnya polygon COCO multipart yang belum dapat dipertahankan. Sertakan respons untuk nama tujuan yang sudah dipakai, arsip melebihi batas server, dan ruang penyimpanan habis. Publikasi tersedia hanya setelah inspeksi lulus. Dataset terlihat di pemilih training setelah publikasi berhasil.

## 3. Studio augmentasi · `/preview`

Jadikan ini layar visual utama. Operator memilih dataset siap training, sampel dari split train, dan seed. Tempatkan kontrol tersebut di toolbar bersama **Acak ulang**. Contoh tugasnya adalah menguji apakah motion blur membuat pelat kecil sulit dibaca.

- **Area inspeksi.** Tampilkan **Asli** dan **Hasil** berdampingan dengan rasio aspek yang terjaga, zoom dan posisi yang sinkron, toggle overlay, dan aksi reset zoom. Gunakan foto malam yang sama untuk contoh blur. Letakkan label kelas pada bbox atau polygon. Untuk Mosaic, tampilkan identitas citra penyusun. Pada layar sempit, gunakan pemilih **Asli / Hasil** dalam satu viewport dengan zoom dan posisi tetap.
- **Panel resep.** Kelompokkan mode bawaan Ultralytics, preset, dan kustom. Tampilkan efek aktif, probabilitas, parameter, serta satuan dengan label terlihat. Motion blur 10% dan kernel 3–5 memakai kontrol terpisah. Letakkan ukuran input dan konteks epoch dalam pengaturan lanjutan. Pada tampilan sempit, panel dapat dilipat sambil mempertahankan nilai draf.
- **Dua cara mencoba.** **Coba efek** memaksa satu transformasi pada sampel dan mempertahankan probabilitas tersimpan. **Coba resep** menggunakan urutan serta probabilitas efektif dari pipeline trainer. Tandai mode yang menghasilkan gambar. Jelaskan dengan singkat saat transformasi kebetulan tidak terpilih atau tidak berlaku.
- **Hasil dan handoff.** Tampilkan seed, konteks resep, serta selisih dari preset asal. **Simpan sebagai preset baru** meminta nama unik. **Gunakan untuk training** membawa resep dan seed ke draf, tanpa meluncurkan job. Letakkan status render di dekat hasil. Jika input berubah atau render gagal, beri label **Hasil draf sebelumnya** pada gambar terakhir dan sediakan **Coba lagi** dengan nilai terbaru.

Frame desktop utama memperlihatkan uji Motion blur pada pelat kecil. Buat satu varian saat render gagal dan satu frame sempit dengan pemilih Asli/Hasil. Di layar ini, pencarian gambar, zoom, toggle anotasi, parameter, dan hasil harus bisa digunakan tanpa berpindah halaman.

## 4. Training · `/jobs` pada mode Training

Gunakan satu halaman **Jalankan job** dengan pilihan mode **Training / Detect**. Pada desktop, tempatkan formulir dalam kolom utama dan ringkasan di sampingnya. Di layar sempit, letakkan ringkasan setelah formulir sebelum konfirmasi.

1. **Proyek dan sumber.** Pilih atau buat proyek, pilih pretrain atau fine-tune, task detect atau segment, dan dataset. Pretrain memilih bobot awal. Fine-tune memilih checkpoint yang sesuai dan dapat memakai dataset yang sudah digabung atau opsi menggabungkan data lama dan baru. Tampilkan sumber kedua ketika merge dipilih. Arahkan operator ke sumber yang perlu diganti jika dataset identik atau urutan kelas tidak cocok.
2. **Parameter.** Tampilkan epochs, batch, ukuran input, persetujuan citra tanpa anotasi, serta resep augmentasi. Gunakan fixture 100 epochs, batch 16, dan 640 px. Ukuran gambar mengikuti kelipatan 32 sesuai batas API. Auto-tune hanya muncul untuk fine-tune detect yang memenuhi syarat. Pertahankan draf saat operator berpindah ke Studio atau kembali dari konfirmasi.
3. **Tinjau dan jalankan.** Lengkapi ringkasan dengan identitas proyek, stage, sumber dataset, task, bobot/checkpoint beserta run asal jika tersedia, parameter, pilihan background, dan selisih resep. Sertakan pilihan auto-tune bila berlaku. Tampilkan error dekat field dan alasan saat aksi belum tersedia. Setelah konfirmasi, tampilkan **Menyiapkan job** dan tautan **Buka run** begitu identitasnya tersedia. Saat runner sibuk, pertahankan draf dan tampilkan alasan konflik.

## 5. Detail run · `/runs/{id}`

Letakkan breadcrumb **Riwayat run**, identitas lengkap, status, fase worker, dan waktu pembaruan di atas log. Berikan area log lebar dengan latar hijau gelap. Pada desktop, gunakan kolom pendamping untuk artefak, resep, atau ringkasan hasil. Di viewport sempit, susun identitas, status, tindakan, log, lalu artefak.

- **Log.** Buka bagian terbaru dan sediakan cara mengambil log sebelumnya jika tersedia. Saat operator membaca bagian lama, pertahankan posisi gulir dan berikan aksi **Ke log terbaru**. Gunakan loading dan kondisi log belum tersedia. Pada run gagal, tampilkan ringkasan alasan dan kode keluar jika tersedia, dengan detail di log.
- **Stop dan resume.** Saat training memenuhi syarat, tampilkan **Stop setelah checkpoint** dan konfirmasi yang menyebut run. Sesudah diterima, tampilkan **Stop diminta · Menunggu checkpoint**. Ubah status setelah worker mengonfirmasi perubahan. **Lanjutkan training** muncul hanya ketika run memiliki kemampuan resume dari server dan memakai snapshot serta checkpoint run tersebut.
- **Artefak.** Tawarkan unduhan yang tersedia, misalnya `best.pt`, metrik, atau konfigurasi augmentasi efektif. Jika ada auto-tune, tampilkan resep yang diajukan, kandidat, dan hasil terpilih jika data tersedia. Pada Detect yang selesai, utamakan **Unduh paket CVAT**. Untuk Detect/Reformat gagal, jalur pemulihan berupa job baru.
- **Koneksi.** Jika API tak terjangkau, pertahankan status terakhir dengan waktu pembaruan dan banner **Koneksi terputus · Menampilkan data terakhir**. Pulihkan status dan log ketika koneksi kembali. Tautan detail harus tetap dapat dibuka kembali setelah refresh.

Gunakan label run konsisten antara tabel dan detail. **Memulai**, **Berjalan**, **Stop diminta**, **Selesai**, **Terhenti**, **Gagal**, dan **Tidak diketahui** berasal dari status server. Tampilkan epoch aktual jika worker menyediakannya. Buat frame **Berjalan**, **Stop diminta**, **Gagal**, dan **Selesai dengan artefak**, serta satu varian koneksi terputus.

## 6. Detect · `/jobs` pada mode Detect

Gunakan shell dan susunan review yang sama seperti Training. Formulir berisi **Proyek**, **Checkpoint**, **Folder citra**, **Confidence** (awalnya 0,25, rentang 0–1), dan **Nama hasil**. Pemilih checkpoint memperlihatkan asal run agar operator bisa membedakan model terbaru dari model lain. Ringkasan menampilkan sumber citra, checkpoint terpilih, threshold, dan nama tujuan. Jika tujuan sudah ada, tampilkan error di nama hasil dan biarkan operator memilih nama baru. Setelah konfirmasi **Jalankan Detect**, arahkan operator ke detail run untuk memantau job dan mengunduh `cvat.zip` setelah selesai.

## Catatan teknis untuk slicing

| Area | Kontrak yang perlu tercermin di desain |
|---|---|
| Arsitektur | React + TypeScript + Vite, HTML semantik dan CSS. Browser memanggil FastAPI lewat origin internal yang sama. Operasi berat berjalan di proses worker terpisah. Training dan Detect tetap dapat berjalan saat tab ditutup. Akses operator dikelola oleh deployment internal. |
| Identitas dan sumber | URL detail memakai ID buram yang diterbitkan server. Tampilkan identitas manusia `PROJECT/STAGE/run_NNN` atau `PROJECT/RUN_ID`. Picker mengirim ID sumber terdaftar. Tujuan menerima nama yang divalidasi server. Unduhan memakai URL artefak dari respons. |
| Pemantauan | Di bawah `/api/v1`, daftar dan detail berasal dari `/runs`. Log dibaca bertahap lewat `/runs/{id}/log` dengan cursor. Tangani reset cursor dan log kosong. Lakukan polling saat layar aktif hingga status akhir terbaca. Pisahkan status koneksi, operasi peluncuran, dan lifecycle run. |
| Launch dan kontrol | `POST /runs` mengembalikan referensi operasi. Pantau `/operations/{id}` hingga `run_href` tersedia. Saat klik ganda atau retry dari permintaan yang sama, gunakan kembali kunci idempotensi. Tampilkan aksi training berdasarkan `can_stop` dan `can_resume`. |
| Impor | Unggahan tus memakai offset dari server untuk lanjut. Inspeksi dan publikasi adalah tindakan terpisah melalui `/imports` dan `/imports/{id}/publish`. Validasi, pemetaan kelas, split, serta persetujuan background berasal dari pipeline Python. |
| Preview | Renderer CPU memakai pipeline augmentasi Python. UI menerima citra dan koordinat bbox/polygon, lalu menggambar overlay 2D mengikuti ukuran viewport dan transformasi zoom. Abaikan hasil untuk revisi draf lama. Jadikan seed dan konteks sampel bagian dari inspeksi. |
| Batas desain | Preview saat ini memakai dataset terbit. Inspeksi langsung terhadap calon dataset gabungan dengan asal sampel merupakan kelanjutan roadmap. Perubahan nama tampilan dataset masih melalui TUI. Evaluasi mandiri, HPO mandiri, dan ekspor model memiliki jalur CLI. Cakupan frame berfokus pada perjalanan operator di atas. |

## Serah terima visual

- Sertakan referensi komponen untuk navigasi, tabel run, status, tombol, formulir, banner, progres, dialog, log, pemilih citra, dan overlay. Tunjukkan state default, hover, fokus, disabled, loading, serta error pada komponen yang relevan. Gunakan hubungan token **nilai dasar → fungsi semantik → komponen**, misalnya `--teal-700 → --accent → --button-bg`.
- Pastikan label persisten, urutan fokus mengikuti urutan baca, ikon tanpa teks punya nama aksesibel dan tooltip, serta dialog mengembalikan fokus ke pemicunya. Gunakan kontras teks normal minimal 4,5:1 dan status yang terbaca tanpa warna. Nomor run, nama panjang, dan pesan gagal harus tetap bisa dibaca pada lebar 375 px dan zoom browser 200%.
- Gunakan motion singkat hanya untuk menjelaskan perubahan panel atau hasil dan hormati `prefers-reduced-motion`. Tampilkan progres dengan nilai terukur dari server. Pertahankan layout dan fokus selama refresh data.
- Tunjukkan jalur klik utama pada hasil desain. Dari laporan impor, buka dataset di Studio. Dari Studio, terapkan resep ke draf training. Dari peluncuran, buka run. Dari run Detect yang selesai, unduh CVAT. Perlihatkan juga bagaimana operator kembali dari satu kondisi gagal yang bisa diperbaiki.

## Rujukan repo

- Cakupan, alur, serta kriteria penerimaan ada di [PRD refaktor web](PRD-refaktor-web.md).
- Palet, perilaku layar, dan komponen acuan ada di [panduan desain web](panduan-desain-web.md).
- Stack, kontrak, dan status pilot ada di [rancangan teknis web](rancangan-teknis-web.md).
- Untuk slicing, lihat [frontend saat ini](../web/src/) dan [entry point API](../src/app/web.py).
