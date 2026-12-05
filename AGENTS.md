# Panduan agen YOLO-Pipeline

Panduan ini berlaku untuk seluruh repositori. Target refaktor adalah aplikasi web untuk operator YOLO dengan worker di server Linux on-prem. Gunakan browser untuk memilih proyek dan dataset, menjalankan pekerjaan, memantau hasil, dan menangani kegagalan. Google Colab berada di luar target pengembangan, pengujian, dan deployment web. Arahkan fitur antarmuka baru ke web. Gunakan TUI sebagai referensi perilaku selama migrasi.

## Dasar pembagian peran

Untuk pekerjaan web, mulai dari [PRD](docs/PRD-refaktor-web.md). Product/UX memiliki [panduan desain](docs/panduan-desain-web.md) dan menyerahkan rancangan layar ke Frontend. Lead bersama Backend dan Platform memiliki [rancangan teknis](docs/rancangan-teknis-web.md). Perbarui dokumen terkait saat keputusan implementasi berubah.

Titik masuk TUI saat ini adalah `scripts/app.py`. Alur operator berada di `src/app/tui.py`, termasuk penyusunan konfigurasi dan permintaan stop. `src/app/__main__.py` juga melayani CLI dan perintah internal worker. `src/app/runner.py` mengalokasikan run, menyimpan snapshot, dan menjalankan worker terpisah lewat tmux. Pemisahan ini memungkinkan web memakai pipeline Python yang sama. Menghapus seluruh CLI saat melepas TUI akan memutus pemanggilan worker.

Gunakan peran berikut sesuai pekerjaan. Satu agen boleh memegang beberapa peran. Tetapkan satu penanggung jawab untuk setiap perubahan dan libatkan peran lain ketika kontrak miliknya terdampak.

| Peran | Keputusan dan hasil yang menjadi tanggung jawabnya |
|---|---|
| Lead Fullstack / Integrator | Petakan satu alur operator dari browser sampai artefak. Tetapkan batas perubahan, kontrak antarlapisan, urutan integrasi, dan bukti penerimaan. Pilih stack saat implementasi dengan mempertimbangkan cara tim menjalankannya di server. |
| Product / UX Designer | Terjemahkan alur TUI menjadi tugas operator. Tentukan informasi yang dibutuhkan sebelum meluncurkan job, perbedaan status, aksi yang tersedia, serta cara pengguna pulih dari kesalahan. Serahkan alur dan contoh layar ke Frontend. |
| Frontend Engineer | Bangun halaman, formulir, navigasi, log, serta visualisasi dari kontrak API. Tangani validasi isian, fokus keyboard, kegagalan koneksi dan pemulihan status setelah refresh. Memiliki implementasi motion dan 3D bila fitur memerlukannya. |
| Backend / Job Engineer | Sediakan API untuk proyek, dataset, run, status, log, dan artefak yang dibutuhkan alur. Gunakan kembali `src/app/projects.py`, `dataset.py`, dan `runner.py` dalam paket yang sama. Miliki validasi server, penanganan permintaan ganda, serta kontrak error yang bisa ditindaklanjuti operator. |
| ML / Computer Vision Engineer | Miliki arti parameter, format dataset detect/segment, split, augmentasi, tuning, checkpoint, evaluasi, dan ekspor. Periksa perubahan terhadap `src/data/`, `src/training/`, `src/evaluation/`, `src/export/`, dan `configs/` saat alur menyentuhnya. Berikan contoh konfigurasi atau artefak valid untuk pengujian. |
| Platform / MLOps Engineer | Miliki cara menjalankan layanan web dan worker Linux, akses GPU, tmux, volume dataset/output, izin akun layanan, dan prosedur restart. Gunakan `configs/environment/on_prem.yaml` dan alur deploy yang ada sebagai acuan. Verifikasi job dapat dipantau kembali setelah koneksi browser terputus. |
| QA / Integration Engineer | Turunkan kriteria penerimaan menjadi pengujian lintas browser, API, dan worker. Periksa identitas run, penolakan input, akses artefak, regresi ML yang relevan, serta bukti sebelum alur lama dipensiunkan. |

## Aturan penggunaan skill

Baca `SKILL.md` skill yang cocok sebelum mengerjakan bagian terkait. Skill desain proyek berada di `.agents/skills/<nama>/`. Skill engineering, motion, dan 3D di bawah ini tersedia pada instalasi pengguna di `~/.agents/skills/<nama>/`. Pada mesin lain, periksa katalog skill sesi. Bila skill yang diperlukan tidak tersedia, sebutkan keterbatasannya. Pemilihan skill dan penambahan dependensi aplikasi merupakan dua keputusan terpisah.

| Pemicu | Skill yang digunakan | Aturan dan bukti yang diharapkan |
|---|---|---|
| Membuat, mengubah, atau meninjau layar operator | `ui-ux-pro-max` | Mulai dari tugas operator. Untuk fondasi dashboard, jalankan dari root: `python .agents/skills/ui-ux-pro-max/scripts/search.py "YOLO training operations dashboard" --design-system`. Terapkan rekomendasi yang sesuai. Uji label form, urutan fokus, kontras, dan tampilan sempit. Beri teks pada setiap status penting. |
| Mendefinisikan komponen atau pola visual lintas layar | `design-system`; gunakan `ui-styling` untuk implementasi komponen bila cocok dengan stack | Pakai kembali token dan komponen. Warna, label, dan perilaku status job harus konsisten di daftar run dan detailnya. |
| Menambah transisi atau umpan balik bergerak | `animate` | Nyatakan perubahan apa yang perlu dipahami operator. Untuk transisi sederhana utamakan CSS dengan properti eksplisit. Uji interaksi cepat dan `prefers-reduced-motion`. Log yang terus bertambah harus tetap terbaca. Tampilkan progres berdasarkan data worker. |
| Memerlukan inspeksi spasial 3D | `threejs-webgl`; tambahkan `react-three-fiber` bila frontend memakai React untuk scene tersebut | Sebutkan data spasial dan tugas inspeksinya. Bounding box dan mask pada citra cukup memakai overlay 2D. Untuk fitur 3D, muat renderer saat dibutuhkan, lepaskan resource saat keluar, dan uji jalur alternatif ketika WebGL tidak tersedia. |
| Aset visual, identitas, atau materi komunikasi diminta | `design`, `brand`, `banner-design`, atau `slides` sesuai keluaran | Pilih skill khusus untuk hasil yang diminta. Gunakan citra dataset atau fixture yang sesuai untuk memeriksa overlay dan hasil deteksi. |
| Implementasi dan pemeliharaan | `ponytail` untuk perubahan kode; pilih `lean-build` untuk fitur baru, `safe-refactor` untuk pemindahan logika, `migration` untuk perubahan kontrak atau format | Gunakan jalur kode yang sudah ada. Catat perilaku sebelum dan setelah memindahkan logika. Untuk migrasi format, buktikan pembacaan data lama dan jelaskan cara kembali ke versi sebelumnya. |
| Diagnosis, perbaikan, dan verifikasi | `investigate-first` bila penyebab belum jelas, `surgical-patch` untuk perbaikan terlokalisasi, `ponytail-review` untuk review, `verify-and-stop` untuk validasi akhir | Reproduksi masalah dengan fixture terkecil yang relevan. Laporkan perintah, hasil, dan batas verifikasi. |

## Kontrak implementasi web

- **Browser → API → runner → worker.** Backend mengembalikan identitas run yang dapat dibuka kembali. Training, detection, dan reformat berjalan di luar siklus hidup request. Saat pengguna membuka kembali halaman, ambil status dan log dari server. Putusnya koneksi ditampilkan sebagai masalah koneksi, terpisah dari status job.
- **Satu sumber aturan bisnis.** Ekstrak operasi yang masih tertanam di TUI atau CLI ke fungsi aplikasi ketika alurnya dipindah. Browser boleh melakukan validasi awal. Backend memeriksa ulang parameter dan memakai validasi pipeline yang sama, termasuk persetujuan background image dan kecocokan label dengan task.
- **Identitas dan riwayat.** Pakai identitas lengkap seperti `PROJECT/STAGE/run_001` untuk training bertahap. Nomor pendek dapat berulang. Baca juga layout lama dan utility job di `output/PROJECT/RUN_ID`. Pertahankan snapshot konfigurasi, manifest, status, log, dan checkpoint milik run yang dipilih.
- **Siklus hidup job.** Hormati lock runner. Uji dua permintaan launch yang berdekatan dan pastikan satu aksi operator tidak memulai dua pekerjaan. Bedakan permintaan stop dengan konfirmasi worker sudah berhenti. Tawarkan stop setelah checkpoint dan resume hanya untuk training yang memenuhi syarat runner. Untuk detection dan reformat, kegagalan diikuti peluncuran job baru.
- **Batas akses web.** Terima ID proyek, dataset, run, dan artefak yang dikenali server. Resolusi path serta pemeriksaan root yang diizinkan dilakukan di server, termasuk untuk symlink. Pilih operasi worker dari daftar aksi yang didukung. Konfigurasi akses operator sebelum membuka layanan di jaringan. Simpan kredensial deploy di sisi server dan saring informasi sensitif dari respons serta log browser.
- **Lingkungan.** Gunakan konfigurasi on-prem dan direktori yang dapat dikonfigurasi. Alur web harus dapat dijalankan dari browser biasa tanpa notebook, mount Google Drive, atau setup Colab. Pisahkan penghapusan aset legacy dari pemindahan fitur, periksa pemanggilnya terlebih dahulu.

## Urutan kerja dan kriteria selesai

1. **Pilih satu alur.** Awali migrasi dengan alur baca-saja berupa daftar run → detail → status/log. Run lama dapat menjadi fixture sehingga tim bisa memeriksa integrasi tanpa meluncurkan training. Lanjutkan ke pemilihan proyek/dataset, konfigurasi dan peluncuran training, stop/resume, lalu utility job sesuai prioritas operator.
2. **Sepakati contoh konkret.** Lead, UX, Backend, dan ML yang terlibat menyepakati contoh input, identitas run, respons sukses/gagal, dan tindakan pengguna. Jika pekerjaan dibagi, tetapkan pemilik file bersama sebelum mengeditnya. Serahkan contoh respons ke Frontend dan QA agar keduanya menguji kasus yang sama.
3. **Uji melalui jalur pengguna.** Untuk riwayat, jalankan `python -m pytest tests/test_run_layout.py tests/test_projects.py` dan buka dua run bernomor sama dari proyek atau stage berbeda melalui browser. Untuk launch dan kontrol job, gunakan `tests/test_training_app.py` serta `tests/test_utility_jobs.py` sesuai perubahan. Tambahkan uji API/browser untuk perilaku baru yang belum tercakup. Periksa kondisi kosong, gagal, refresh, dan aksi yang tidak tersedia untuk jenis job tersebut.
4. **Bedakan bukti lokal dan server.** Gunakan fixture sementara untuk tes rutin. Verifikasi perubahan integrasi GPU/tmux pada server on-prem dengan job uji terisolasi. Laporkan hasil aktual, lingkungan, skill yang dipakai, dan apa yang masih perlu diuji. Keberhasilan tes dengan worker tiruan hanya membuktikan bagian yang diuji.
5. **Alihkan titik masuk.** Setelah alur pengganti lulus uji browser dan worker, arahkan petunjuk operator di `README.md` dan `SETUP.md` ke web. Saat memensiunkan TUI, telusuri referensi Textual, launcher, tes, dan dependensinya. Verifikasi kembali CLI worker serta akses ke run yang sudah ada.
