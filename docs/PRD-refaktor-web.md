# PRD — YOLO Pipeline untuk operator web

**Rilis pertama · Tim internal · Satu server Linux on-prem**

Product/UX dan Frontend menggunakan [panduan desain web](panduan-desain-web.md) untuk spesifikasi layar, token, prototipe dan review. Lead, Backend, ML, Platform dan QA menggunakan [rancangan teknis web](rancangan-teknis-web.md) untuk baseline stack, kontrak API, worker, penyimpanan dan deployment.

Operator dapat membawa dataset beranotasi dari laptop atau server, memeriksa bagaimana anotasinya dibaca, mencoba augmentasi pada contoh nyata, menjalankan training, lalu menggunakan model untuk membuat pre-annotation berikutnya. Keputusan tentang format, akses tim, cakupan web, dan preview sudah disepakati. Batas ukuran ZIP ditentukan dari pengukuran pilot.

## 1. Hasil yang harus dicapai

| Pengguna | Tugas | Bukti keberhasilan rilis |
|---|---|---|
| Operator dataset | Mengubah ekspor anotasi menjadi dataset siap training | Setiap kombinasi format dan task yang didukung lolos dari impor hingga pembacaan oleh trainer. Laporan mencocokkan jumlah gambar, kelas, objek dan split dengan fixture rujukan. |
| Operator training | Memilih dataset, checkpoint dan resep fine-tuning dengan mengetahui dampaknya pada citra dan label | Operator dapat mengubah satu parameter, membandingkan hasil pada gambar yang sama, dan mengenali resep yang dikirim ke run dari ringkasan peluncuran. |
| Tim ML | Menelusuri eksperimen dan menggunakan checkpoint yang tepat | Run lama dan baru dapat dibedakan, dipantau kembali, dihentikan setelah checkpoint, dan dilanjutkan sesuai kemampuan runner. |
| Pengelola server | Menjalankan layanan bagi satu tim dengan proyek bersama | Operator berwenang dapat mengakses web dari jaringan tim. Refresh, putus koneksi, atau restart layanan web mempertahankan akses ke job dan artefaknya. |

**Cakupan web** meliputi Training, Log, Detect, Reformat/Impor, serta penelusuran proyek, dataset, model, dan artefak yang dibutuhkan keempat alur. Evaluasi mandiri, HPO mandiri dan ekspor model tetap didukung melalui CLI. Auto-tune yang merupakan bagian dari fine-tuning deteksi masuk cakupan web. Target deployment adalah on-prem. Dukungan Colab, editor anotasi manual, dan ekspor inferensi ke format tambahan berada di luar rilis ini.

## 2. Perilaku acuan dan kontrak kompatibilitas

| Area | Acuan implementasi | Perilaku yang harus terbukti setelah migrasi |
|---|---|---|
| Proyek dan dataset | `src/app/projects.py`, `src/app/dataset.py` | Buat/pilih proyek, temukan dan pindai ulang dataset, ubah nama tampilannya, baca YAML dataset yang dipindah. Untuk fine-tuning, pilih dataset yang sudah digabung atau gabungkan dataset lama dan baru. Tolak sumber identik dan susunan kelas yang berbeda. Pertahankan sumber dan split. |
| Training | `src/app/tui.py`, `src/app/runner.py`, `src/app/tuning.py` | Pretrain dengan bobot awal pilihan, fine-tune dengan checkpoint proyek, task detect/segment, epochs, batch, ukuran gambar, kebijakan background, serta mode augmentasi bawaan/preset/kustom. Tampilkan bobot terpilih dan parameter sebelum submit. Pertahankan konfigurasi lanjutan dan CLI yang sudah dipakai. |
| Riwayat dan kontrol | `src/app/runner.py`, `src/app/__main__.py` | Baca `output/PROJECT/STAGE/run_NNN` serta layout lama dan utility job `output/PROJECT/RUN_ID`. Gunakan identitas lengkap untuk lookup. Tampilkan status, fase, log terakhir, alasan gagal, kode keluar dan artefak bila tersedia. |
| Detect | `scripts/infer_cvat.py`, `src/app/projects.py` | Pilih proyek, direktori gambar, model proyek terbaru atau checkpoint lain, threshold keyakinan (awal 0,25), dan tujuan baru. Tampilkan ringkasan. Hasil bisa dimasukkan ke CVAT untuk review. |
| Reformat | `scripts/reformat_cvat.py`, `tests/test_split_policy.py` | Ekspor CVAT YOLO 1.1 tetap dapat menjadi dataset Ultralytics. Pertahankan alur berbasis folder serta pembagian 80/20 untuk kumpulan tanpa split evaluasi. |
| Operasi dan alat mandiri | `Makefile`, `make.ps1`, `scripts/`, `docs/inference-checkpoints.md` | Petakan pemanggil CLI, upload/sync, checkpoint untuk resume dan inferensi, evaluasi, tuning dan ekspor sebelum mengubah entry point. Perintah worker Linux harus tetap bisa diluncurkan secara noninteraktif. |

## 3. Perjalanan operator

1. **Buka proyek.** Operator melihat proyek tim dan run terakhir. Tautan detail memakai identitas lengkap, sehingga dua proyek dengan `run_001` membuka data yang tepat.
2. **Siapkan data.** Pilih dataset siap training, folder sumber di server, atau unggah ZIP. Untuk impor, periksa kandidat format, task, pemetaan kelas, contoh anotasi dan pembagian split. Dataset muncul di pemilih setelah publikasi berhasil.
3. **Siapkan training.** Pilih pretrain/fine-tune, dataset, task dan bobot. Untuk fine-tuning tersedia opsi menggabungkan data. Pilih contoh dari split training yang akan dipakai. Bila sumber lama dan baru akan digabung, contoh menampilkan asalnya.
4. **Periksa augmentasi.** Pilih preset, aktifkan efek, ubah parameter, dan bandingkan hasil pada sampel yang sama. Tinjau selisih resep, parameter training, serta pilihan auto-tune sebelum meluncurkan.
5. **Pantau dan lanjutkan.** Detail run tetap dapat dibuka saat operator kembali. Untuk training aktif, permintaan stop menunggu checkpoint. Run yang memenuhi syarat bisa dilanjutkan dengan snapshot aslinya. Perubahan resep menggunakan run fine-tuning baru.
6. **Gunakan model.** Dari proyek, jalankan Detect pada folder citra baru. Buka lokasi hasil dan status job. Setelah operator mereview hasil di CVAT, ekspor yang sudah dikoreksi dapat masuk kembali melalui Impor.

## 4. Impor dataset dan unggahan

| ID | Masukan | Kontrak penerimaan |
|---|---|---|
| IMP-1 | CVAT YOLO 1.1 | Baca daftar nama kelas, pasangan citra/label, dan bounding box ternormalisasi. Kenali paket lazim dengan `obj.names` dan `obj_train_data/`. Daftar gambar tunggal pada paket tanpa validasi mengikuti alur split 80/20. |
| IMP-2 | Ultralytics YOLO, termasuk ekspor Roboflow dalam format YOLO | Baca `data.yaml`, nama kelas, direktori gambar/label dan split. Dukung kotak detect dan polygon segment. Pertahankan kompatibilitas dengan dataset yang sudah bisa dibaca loader. Jika struktur di luar dukungan pembaca, jelaskan bagian yang perlu diperbaiki. |
| IMP-3 | COCO Instances JSON dan gambar | Cocokkan berkas menggunakan referensi gambar, petakan category ID ke indeks kelas, dan tampilkan pemetaannya. Untuk detect, gunakan bbox sesuai dimensi gambar. Untuk segment, normalisasi polygon yang dapat direpresentasikan secara utuh. Blokir publikasi jika representasi target akan menghilangkan informasi anotasi yang diperlukan untuk task pilihan, termasuk multipart, crowd atau RLE yang belum didukung. |
| IMP-4 | Folder server dan ZIP dari browser | Kedua jalur memakai validator yang sama. Pada ZIP, tampilkan byte diterima, total, dan status. Setelah koneksi putus, operator bisa melanjutkan bagian tersisa. Retry bagian terakhir atau finalisasi berulang menghasilkan satu impor. |
| IMP-5 | Validasi dan publikasi | Identifikasi format dari struktur dan isi. Minta pilihan bila ambigu. Periksa citra, ukuran, label, referensi, koordinat, kelas, file bernama sama di subfolder berbeda, dan sampel tanpa objek. Tampilkan jumlah per split/kelas, contoh overlay, serta rincian error sampai ke berkas/objek. Pisahkan background yang disetujui dari label hilang atau rusak. |

Simpan split sumber yang sudah lengkap, termasuk test bila tersedia. Untuk sumber tanpa split, tawarkan train/val 80/20 dengan seed tercatat. Sumber yang mengklaim memiliki split tetapi referensinya rusak harus dikoreksi. Gunakan area sementara sampai validasi selesai. Publikasikan dataset baru beserta ringkasan asal, pemetaan kelas, dan split. Kegagalan ekstraksi, disk penuh, atau pembatalan memiliki status yang bisa dipahami dan tidak menghasilkan dataset parsial di pemilih. Lindungi sumber asli serta tujuan yang sudah ada.

## 5. Meja kerja augmentasi fine-tuning

**Keputusan desain utama.** Operator memilih dataset dan task sebelum preview. Layar menggunakan sampel asli dari split training, termasuk sampel background yang diizinkan. Pada desktop, tempatkan citra asli dan hasil pada skala yang dapat dibandingkan, dengan kontrol di samping. Pada layar sempit, pertahankan sampel dan posisi pembesaran saat berpindah antara asli dan hasil. Operator dapat menyorot pelat atau objek kecil untuk melihat dampak blur.

| ID | Interaksi | Kriteria penerimaan |
|---|---|---|
| AUG-1 | Pilih resep | Tersedia mode bawaan Ultralytics, preset proyek yang ada, serta konfigurasi kustom. Untuk preset, panel menampilkan efek aktif/nonaktif, probabilitas, parameter, rentang dan satuan yang sesuai. Contoh: probabilitas motion blur 10% dan kernel 3–5 adalah dua kontrol berbeda. Validasi nilai mengikuti schema/factory training. |
| AUG-2 | Coba efek | Pilih satu transformasi, gambar dan nilai uji. Paksa efek muncul sekali untuk melihat konsekuensinya. Labeli hasil sebagai uji efek. Nilai probabilitas resep tetap tersimpan. Untuk efek multi-gambar, tampilkan juga sumber yang ikut komposisi. |
| AUG-3 | Coba resep | Terapkan urutan dan probabilitas efektif melalui pipeline Python yang dipakai trainer, termasuk geometri, Mosaic dan overlay bbox/polygon bila aktif. Untuk mode bawaan, ambil pipeline native. Catat task, ukuran input, sampel sumber, versi resep, seed dan fase/epoch bila memengaruhi hasil. Dengan konteks dan versi lingkungan yang sama, ulangi contoh terkunci. **Acak ulang** menghasilkan percobaan baru. |
| AUG-4 | Periksa anotasi | Operator bisa menyembunyikan atau menampilkan label. Setelah crop atau Mosaic, koordinat dan objek yang tersisa sesuai keluaran dataloader. Gambar background dapat ditampilkan. Kondisi ketika transformasi tidak terpilih atau tidak berlaku untuk task dijelaskan. |
| AUG-5 | Terapkan perubahan | Edit berlaku pada draf run. Tampilkan selisih dari preset asal dan pilihan eksplisit **Simpan sebagai preset baru** dengan nama unik. Snapshot saat launch memuat konfigurasi hasil resolusi. Jika auto-tune menguji motion blur nonaktif, detail run membedakan resep yang diajukan, kandidat dan resep final. |
| AUG-6 | Tangani respons dan kegagalan | Perubahan cepat hanya menampilkan hasil untuk draf terbaru. Saat render gagal, tandai preview sebelumnya sebagai hasil draf lama. Operator dapat memperbaiki input dan mencoba lagi. Preview tidak meluncurkan training atau mengambil alih GPU dari run aktif. |

**Bukti kesetaraan.** Preview lama di `scripts/visualize_augmentations.py` berguna sebagai acuan fotometrik. Untuk preview resep lengkap, ML dan QA membandingkan gambar serta target dari fixture ber-seed dengan dataloader training pada task, ukuran, fase, dan versi library yang sama. Uji minimal meliputi identitas saat augmentasi dinonaktifkan, gamma, motion blur, transformasi geometri, Mosaic aktif, bbox, polygon dan background. Hasil preview merupakan satu sampel yang mungkin muncul dari resep itu. Setelah training dimulai, operator dapat memeriksa konfigurasi efektif dan sampel batch yang dihasilkan run jika tersedia.

## 6. Kontrak aplikasi, akses dan operasi

- **Browser dan layanan.** UI mengirim ID sumber, konfigurasi bertipe, serta identitas permintaan untuk aksi yang mengubah state. Backend memvalidasi, memanggil layanan aplikasi yang juga bisa dipakai CLI, lalu memberikan ID operasi atau job untuk pemantauan. Worker terpisah menangani pekerjaan panjang. Gunakan kembali runner, lock, direktori output dan pembaca status yang ada. Baseline implementasi memakai FastAPI dan polling log per cursor. Lead memvalidasinya pada fase 0.
- **Antarmuka minimum.** Sediakan operasi untuk daftar/buat proyek, pencarian dataset/checkpoint, mulai/lanjut/finalisasi unggahan, inspeksi/publikasi impor, daftar/simpan preset, preview, launch, daftar/detail run, baca log bertahap, stop, resume dan akses artefak. Untuk tiap operasi, Backend menyerahkan contoh sukses, input keliru, sumber hilang, konflik dan aksi yang dapat diulang kepada Frontend dan QA.
- **Konsistensi.** Klik ganda atau retry akibat timeout harus mengarah ke satu aksi. Dua operator yang berebut runner menerima status aktual dan alasan konflik. Stop yang baru diminta dibedakan dari worker yang sudah berhenti. Sambungan browser yang terputus dibedakan dari job gagal. Pada resume auto-tune, hormati trial yang sudah selesai serta checkpoint final yang tersedia.
- **Akses satu tim.** Platform membatasi layanan ke operator tim yang berwenang melalui mekanisme akses internal deployment. Proyek, status dan operasi job dibagi dalam tim tersebut. Server memvalidasi root untuk dataset, checkpoint, output, unduhan dan isi arsip setelah resolusi path. Tetapkan batas ukuran terkompresi, hasil ekstraksi, jumlah file, ruang sementara dan masa simpan unggahan terputus berdasarkan kapasitas server. Berikan alasan penolakan sebelum publikasi.
- **Pengoperasian.** Pisahkan restart web dari terminasi worker. Sediakan cara memeriksa kesehatan worker, ruang disk, status impor dan log per job. Detail run menampilkan file hasil yang benar-benar tersedia. Pembacaan log panjang dan daftar run besar dilakukan bertahap. Uji deployment serta pemulihan pada Linux dengan tmux dan GPU target.

## 7. Standar UI yang bisa dinilai

Gunakan bahasa operator yang sudah dikenal, seperti proyek, dataset, preset, checkpoint, dan run. Pada halaman riwayat, prioritaskan tabel proyek/stage, waktu, status, serta tindakan yang tersedia. Pada halaman preview, utamakan gambar dibanding rangkuman numerik. Gunakan satuan dan nilai aktual di sebelah kontrol. Tampilkan progres dari worker dan byte unggahan yang diterima.

Review desain memakai data representatif, termasuk nama proyek panjang, log gagal, gambar gelap, dan objek kecil. Operator harus bisa mengganti preset, mengubah satu nilai, dan membandingkan gambar tanpa berpindah halaman. Semua aksi utama dapat digunakan dengan keyboard, memiliki label, fokus terlihat, dan status tekstual. Hormati reduced motion. Elemen dekoratif tanpa fungsi operator dikeluarkan saat review. Overlay citra menggunakan 2D. Aturan skill dan tanggung jawab lintas peran mengikuti [AGENTS.md](../AGENTS.md).

## 8. Fase implementasi dan serah terima agen

| Fase dan dependensi | Penanggung jawab dan pekerjaan | Hasil yang membuka fase berikut |
|---|---|---|
| 0 · Baseline | **Lead Fullstack** memetakan entry point dan kontrak lama. **ML** memilih fixture kotak, polygon, background, dan run historis. **QA** merekam hasil baseline. **Product/UX** memetakan tugas operator. | Matriks paritas pada §2 dilengkapi contoh input, hasil, dan tes. Untuk risiko kehilangan anotasi, tersedia fixture yang memang harus ditolak. |
| 1 · Web baca-saja setelah 0 | **Backend** mengekspos proyek, run, log dan artefak. **Frontend** membangun daftar/detail. **Platform** menyiapkan akses internal ke server pilot. | **QA** dapat membuka dua run bernomor sama, melihat legacy run dan memulihkan halaman setelah putus koneksi. |
| 2 · Impor setelah 0 dan kontrak proyek | **ML** menentukan mapping dan validator. **Backend** mengerjakan adapter, staging dan publikasi. **Frontend** mengerjakan upload, preview anotasi serta laporan. **Platform** mengukur disk dan transfer. | Semua IMP lulus dari folder dan ZIP. Dataset terbit dapat dibuka oleh loader training. Dataset gagal tidak muncul. |
| 3 · Preview setelah kontrak dataset dan preset | **Product/UX** menyerahkan rancangan meja inspeksi dan kondisi gagal. **ML** menyediakan renderer dari pipeline trainer. **Backend** mengikat preview ke versi draf. **Frontend** membangun kontrol dan perbandingan. | Semua AUG lulus, termasuk kesetaraan dataloader dan uji tugas satu halaman oleh operator. |
| 4 · Training dan Detect setelah 1–3 | **Backend** memindahkan logika peluncuran dari TUI, memakai lifecycle runner. **ML** memeriksa parameter dan checkpoint. **Frontend** menghubungkan review, launch dan aksi status. | **QA** membuktikan siklus impor → fine-tune → stop/resume → Detect → paket CVAT. Jalur pretrain, segment dan auto-tune diuji terpisah. |
| 5 · Pilot dan peralihan | **Platform** menjalankan beban representatif, menguji restart/rollback dan mendokumentasikan deployment. **QA** menutup matriks regresi. **Lead** menangani selisih paritas dan mengalihkan entry point serta dokumentasi operator. | Bukti penerimaan §9 tersedia. Setelah operator berhasil menyelesaikan alur web, dependensi dan launcher khusus TUI dapat dipensiunkan dengan pemeriksaan pemanggil. |

Gunakan `ui-ux-pro-max` untuk rancangan dan review layar, `design-system` untuk kontrol/status lintas halaman, dan `animate` ketika transisi perlu menjelaskan perubahan. `threejs-webgl` serta `react-three-fiber` relevan bila ada kebutuhan 3D tersendiri. Untuk pemindahan logika gunakan `safe-refactor`, untuk perubahan format/kontrak gunakan `migration`, dan untuk bukti akhir gunakan `verify-and-stop`. Tiap serah terima memuat versi fixture, hasil yang diharapkan, pemilik kontrak, dan perintah atau langkah verifikasi.

## 9. Uji penerimaan dan keputusan rilis

| Skenario | Syarat lulus |
|---|---|
| Impor dan integritas data | Fixture per format/task menghasilkan kelas, koordinat, jumlah dan keanggotaan split yang diharapkan. Referensi rusak, multipart tak terwakili, serta arsip atau path di luar root menghasilkan laporan yang menunjuk penyebabnya. Sumber tetap dapat dipakai kembali. |
| Transfer dan pemulihan | Putuskan jaringan di tengah transfer, lanjutkan, ulangi finalisasi. Isi akhir sama dengan sumber dan tepat satu dataset terbit. Simulasikan ruang habis selama ekstraksi. |
| Fine-tuning dan preview | Operator memilih preset malam, mencoba blur pada pelat yang sama, mengubah gamma, lalu menyimpan draf run. Overlay mengikuti geometri. Snapshot cocok dengan resep saat launch. Preset asal dapat dipilih kembali dengan nilai aslinya. |
| Regresi runner | Latih dari awal dan fine-tune dengan dataset gabungan maupun merge. Tolak mismatch kelas. Uji benturan launch, kegagalan worker, stop setelah checkpoint, resume, serta trial tuning yang sudah selesai. History tetap dapat membaca dua layout run. |
| Operasi nyata | Di Linux target, lakukan minimal satu siklus dengan GPU dan tmux, putuskan browser, restart layanan web, buka kembali log, dan buat output Detect yang dapat dibaca CVAT. Cocokkan hasil CLI relevan sebelum dan setelah ekstraksi logika. |
| Kegunaan dan kapasitas | Operator tim menyelesaikan alur tanpa terminal untuk empat fungsi web. Catat waktu preview, waktu impor, ukuran ZIP, jumlah gambar, penggunaan disk puncak, dan durasi pemulihan unggahan pada dataset pilot. Platform mengusulkan batas dan konfigurasi produksi dari hasil ini. |

Mulai regresi dari `tests/test_run_layout.py`, `test_projects.py`, `test_training_app.py`, `test_training_tui.py`, `test_app_tuning.py`, `test_utility_jobs.py`, `test_split_policy.py`, `test_augmentations.py`, dan `test_inference_checkpoint.py` di direktori `tests/`. Tambahkan tes kontrak API, adapter dan browser untuk perilaku baru. Bukti fixture lokal dan bukti integrasi server dicatat terpisah.

**Peralihan dan rollback.** Jalankan web pilot di atas salinan data uji atau proyek pilot yang terisolasi. Arsipkan konfigurasi layanan aktif sebelum peralihan. Jika ada selisih konversi, lifecycle, atau akses artefak, hentikan peluncuran baru lewat web, biarkan worker aktif menyelesaikan tugas, dan gunakan kembali entry point operator versi sebelumnya. Verifikasi pembacaan run yang dibuat saat pilot. Jangan menghapus atau menimpa dataset, snapshot, dan checkpoint sebagai bagian dari rollback.
