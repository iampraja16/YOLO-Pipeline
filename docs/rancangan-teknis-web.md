# Rancangan teknis aplikasi web YOLO

Baseline usulan untuk implementasi rilis pertama pada satu host Linux. Lead memvalidasi versi, akses internal dan kapasitas host pada fase 0, lalu mengunci dependensi yang lolos smoke test. Kebutuhan produk dan kriteria rilis mengacu pada [PRD](PRD-refaktor-web.md).

## Stack dan kepemilikan

| Lapisan | Tool yang dipilih | Pemilik dan alasan |
|---|---|---|
| Web | React, TypeScript, Vite, CSS custom properties, SVG | Frontend membangun pemilih dataset, draf resep dan pembanding citra dalam satu halaman. Vite menghasilkan aset statis untuk disajikan di jaringan internal. |
| API | Python, FastAPI, Pydantic, Uvicorn | Backend menyediakan kontrak OpenAPI, validasi payload dan adapter tipis untuk layanan proyek, dataset, preview dan runner. Fungsi domain tetap dapat dipanggil CLI. |
| Training dan preview | Ultralytics, PyTorch, Albumentations, OpenCV dan NumPy dari environment ML proyek | ML memakai factory augmentasi serta jalur dataloader asli untuk geometri/Mosaic. Preview di proses CPU terpisah dengan konkurensi terbatas agar tidak mengubah RNG trainer atau memblokir API. |
| Eksekusi job | Runner Python, CLI worker, tmux, lock OS | Backend dan Platform mempertahankan pola worker terlepas dari proses HTTP. Gunakan runtime ML server untuk worker. Impor besar memakai worker CPU dengan staging, terpisah dari lock GPU. |
| Penyimpanan | Filesystem proyek, SQLite lokal melalui `sqlite3` | Snapshot, log, status, dataset dan checkpoint tetap mengikuti layout runner. SQLite menyimpan reservasi permintaan web, referensi upload/impor, dan hubungan ke hasil. Run lama ditemukan dari disk sekalipun belum pernah dibuka di web. |
| Transfer ZIP | Fetch di browser dan endpoint tus 1.0 di FastAPI | Staging file dan offset SQLite bertahan antar-restart. Backend mengaitkan upload lengkap dengan satu hasil publikasi. |
| Deployment | Nginx, systemd, Uvicorn, tmux | Platform menyajikan aset, API dan upload melalui origin HTTPS internal yang sama. Konfigurasi pilot memakai Basic Auth dan memeriksa Origin untuk mutasi API. Uvicorn dan server tmux berjalan dalam cgroup terpisah. |
| Pengujian | pytest, HTTPX/FastAPI TestClient, Playwright | QA memakai fixture dataset dan run sementara untuk tes domain, kontrak API dan browser. Verifikasi GPU/tmux dilakukan pada Linux target. |

Referensi implementasi: [FastAPI dan OpenAPI](https://fastapi.tiangolo.com/features/), [Vite](https://vite.dev/guide/), [protokol upload tus](https://tus.io/protocols/resumable-upload), [Playwright](https://playwright.dev/docs/intro).

## Batas proses dan data

Browser → Nginx → API → layanan aplikasi → worker. Nginx juga melayani bundle web dan meneruskan upload ke FastAPI sesudah pemeriksaan akses. Web dapat dibangun di mesin build. API menjalankan pekerjaan metadata singkat. Operasi yang memindai dataset, menggabungkan file, atau menjalankan model diserahkan ke proses kerja dengan identitas yang dapat dipantau. Import modul ML yang berat dilakukan pada proses yang membutuhkannya.

Mulai dari `src/app/projects.py`, `dataset.py`, `augmentation.py`, `tuning.py` dan `runner.py` dalam paket aplikasi. Ekstrak penyusunan config, permintaan stop dan aturan kelayakan resume dari TUI/CLI saat alurnya dipindah. UI mengirim ID aset yang diterbitkan server. Layanan memetakan ID ke path dalam root terkonfigurasi dan memeriksa hak akses sebelum membuka, mengekstrak atau mengirim file.

## Kontrak API awal

Semua contoh rute aplikasi berada di bawah `/api/v1`. ID run pada URL berupa ID buram satu segmen yang secara reversibel mewakili identitas lengkap, termasuk layout legacy. Frontend menerima URL atau ID dari respons server.

| Operasi | Bentuk kontrak | Perilaku penting |
|---|---|---|
| Proyek dan aset | `GET/POST /projects`, `GET /datasets`, `GET /checkpoints` | Sertakan ID, nama tampil dan konteks proyek. Filter dan batasi hasil daftar. |
| Upload dan impor | Endpoint tus di `/uploads/`. `POST /imports`, `GET /imports/{id}`, `POST /imports/{id}/publish` | Impor menerima ID upload lengkap atau folder terdaftar. Hasil inspeksi mencakup kandidat format, task, kelas, split, sampel dan error. Hanya staging yang lolos dapat dipublikasikan ke tujuan baru. |
| Resep dan preview | `GET/POST /presets`, `POST /previews` | Request membawa dataset, task, sampel, konfigurasi, mode efek/resep, seed dan revisi draf. Balas dengan revisi, sumber komposisi, ukuran citra, koordinat label dan referensi hasil. Abaikan hasil revisi lama saat kontrol berubah. |
| Launch dan kontrol | `POST /runs`, `POST /runs/{id}/stop`, `POST /runs/{id}/resume` | Kembalikan 202 dan referensi operasi untuk pekerjaan yang diterima. Bila persiapan belum mengalokasikan run, tautkan operasi ke ID run saat tersedia. Stop tetap berarti permintaan sampai worker mengonfirmasi checkpoint. |
| Pemantauan | `GET /operations/{id}`, `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/log?cursor=…`, `GET /runs/{id}/artifacts/{assetId}` | Mulai dengan polling status dan log per cursor saat layar aktif. Respons log memiliki cursor berikut dan ukuran terbatas. Jika log dirotasi, beri tahu klien untuk membaca dari awal. Hentikan polling rutin setelah hasil akhir terbaca. |
| Kesehatan pilot | `GET /health` | Laporkan keterjangkauan tmux dan `free_bytes` pada root output dan dataset yang dikonfigurasi. Kembalikan 503 dengan `status: degraded` bila pemeriksaan gagal. Respons tidak memuat path volume atau detail host. |

**Contoh konflik.** Dua tab mengirim launch yang sama. Backend mereservasi `Idempotency-Key` dan hash payload dalam transaksi SQLite sebelum memulai persiapan. Kunci dan isi identik mengembalikan operasi yang sudah tercatat. Kunci yang dipakai ulang dengan isi berbeda menghasilkan 409. Jika worker aktif menguasai runner, tampilkan status sibuk. Setelah restart, rekonsiliasi operasi yang tertunda dengan direktori run atau sesi worker memakai ID korelasi yang disimpan saat alokasi. QA menyimulasikan proses mati di antara alokasi run dan penyimpanan hasil. Lock worker tetap menentukan akses GPU.

**Contoh kegagalan validasi.** Untuk COCO multipart yang belum dapat dipertahankan, respons inspeksi memuat kode masalah, file, ID objek dan alasan. Permintaan publish terhadap hasil itu ditolak. Untuk input API keliru gunakan 422, aset tak ditemukan 404, konflik state 409, dan batas transfer 413. UI memetakan error ke field atau objek yang bisa diperbaiki. Publikasi menggunakan staging dan rename atomik pada filesystem yang sama.

## Serah terima implementasi

- **Fase 0–1:** Lead dan Platform cek versi runtime host, mekanisme autentikasi, lokasi volume, pemisahan proses web/worker dan akses TLS. Backend menyerahkan contoh OpenAPI untuk satu run baru, satu run legacy, dan log per cursor. Frontend dan QA membuktikan detail dapat dimuat ulang dari tautan langsung.
- **Fase 2:** ML menyerahkan fixture dan hasil konversi yang diharapkan. Backend menyerahkan kontrak inspeksi/publikasi. Platform menguji timeout proxy, resume tus, cleanup staging dan ruang disk saat ZIP terkompresi serta hasil ekstraksi ada bersamaan.
- **Fase 3–4:** ML menyerahkan fixture gambar dan label untuk preview ber-seed. Backend mendemonstrasikan retry launch dan rekonsiliasi setelah restart. QA membandingkan preview dengan dataloader serta menguji stop/resume dan Detect lewat browser.
- **Fase 5:** Platform menyerahkan unit layanan, konfigurasi proxy, prosedur backup SQLite dan artefak, serta rollback yang menjaga job aktif. Lead mencatat versi stack yang benar-benar digunakan dan hasil smoke test CLI, browser, GPU dan tmux. Batas ZIP dan konkurensi preview mengikuti hasil pengukuran pilot.

## Hasil fase 0 dan 1

Baseline dimulai dari HEAD `4a5631a` dengan workspace Git bersih. Lead Fullstack mengintegrasikan kontrak Backend, tampilan Product/UX dan Frontend, fixture ML, cara menjalankan lokal dari Platform, serta verifikasi QA.

| Area | Perilaku baseline yang dipakai | Bukti lokal |
|---|---|---|
| TUI dan CLI | `scripts/app.py` dan `python -m src.app tui` menjalankan `TrainingApp`. CLI juga menyediakan `runs`, `train`, `status`, `stop`, `resume`, `evaluate`, serta perintah internal `worker` dan `tool-worker`. | Help CLI utama dan kedua worker terbuka. `test_training_tui.py` mencakup alur operator. |
| Siklus worker | `runner.launch` memvalidasi konfigurasi dan mengalokasikan run per proyek/stage. Snapshot dan manifest ditulis sebelum peluncuran. tmux memulai worker terpisah, lalu worker memakai lock OS `.training.lock`, menulis status atomik dan mengarahkan keluaran ke `train.log`. Penanda `stop` berarti permintaan hingga callback checkpoint mengonfirmasi. Resume training memakai snapshot dan checkpoint, dengan aturan tuning yang sudah ada. | `test_training_app.py`, `test_training_tui.py`, `test_app_tuning.py`, dan `test_utility_jobs.py`. Kasus tmux dan worker memakai pengganti proses di tes lokal. |
| Proyek dan riwayat | `projects.projects` membaca direktori proyek. `runner.history`, `locate` dan `status` membaca layout `PROJECT/STAGE/RUN` dan `PROJECT/RUN`. `_utilities` adalah histori internal, dan tetap terlihat di riwayat semua proyek. | `test_run_layout.py`, `test_projects.py`, `test_web.py` dan fixture browser dengan tiga `run_001` pada identitas berbeda. |
| ML dan integritas data | Set uji mencakup citra dengan bounding box, label polygon serta kasus background. Runner menolak bbox untuk task segment dan label kosong memerlukan persetujuan. | `test_training_app.py`, `test_annotation_parser.py`, `test_augmentations.py` dan `test_split_policy.py`. Validasi dan publikasi format impor baru mengikuti fase 2. |
| Utilitas dan distribusi | Detect menulis paket CVAT ke direktori output baru. Reformat menangani sumber CVAT dengan kebijakan split yang ada. `Makefile`, `make.ps1`, `sync.ps1`, `upload-dataset.ps1` dan skrip di `scripts/` tetap menjadi jalur deploy, upload/sync, evaluasi, tuning dan ekspor. | `test_utility_jobs.py`, `test_split_policy.py`, `test_inference_checkpoint.py` dan empat skenario `test_upload_dataset.ps1`. |

**Stack lokal.** Validasi berjalan pada Windows dengan Python 3.11.9, Node 26.2.0 dan npm 11.13.0. API memakai FastAPI 0.136.3, Pydantic 2.13.4 dan Uvicorn 0.47.0. Frontend mengunci React 19.2.7, TypeScript 5.9.3 dan Vite 7.3.7. Browser diuji melalui Playwright 1.56.1 dengan Chrome lokal. Dependensi runtime API ada di `requirements-web.txt` dan frontend di `web/package-lock.json`. API membaca satu volume output terkonfigurasi langsung dari filesystem. Proses web dan runtime ML dapat memakai environment Python terpisah.

**Kontrak fase 1.** `GET /api/v1/projects` menyediakan daftar pemilih. `GET /api/v1/runs?project=traffic&offset=0&limit=30` mengembalikan `items` dan `total`, diurutkan menurut waktu perubahan status. Parameter opsional `state` memfilter status sebelum paginasi. Setiap item menyediakan `id`, `href`, `identity`, `kind`, `state` dan `updated_at`. Detail menambah `phase`, `error`, `exit_code` dan daftar artefak dengan URL unduhan. Detail Training juga dapat menyertakan parameter, epoch, dan metrik terpilih dari snapshot serta laporan worker. Lokasi dataset dan checkpoint awal ditampilkan sebagai nama, dengan path server tetap di snapshot. Identitas penuh dimuat ulang dari disk saat operator membuka tautan.

| Contoh dari fixture | Detail yang diharapkan |
|---|---|
| `traffic/pretrain/run_001` | `stage: "pretrain"`, `state: "completed"`, `exit_code: 0`, log lebih dari satu bagian dan artefak `best.pt`. |
| `traffic/finetune/run_001` | `stage: "finetune"`, `state: "failed"`, `exit_code: 1`, pesan checkpoint dan log miliknya sendiri. |
| `proyek-pemeriksaan-jalur-lama-dengan-nama-panjang/run_001` | `stage: null`, `state: "interrupted"` dan log historis. |
| `_utilities/reformat_20261205` | `stage: null`, `kind: "reformat"`, log dan artefak kosong. |

`GET /api/v1/runs/{id}/log` membaca log dari awal. Respons memuat `available`, `text`, `next_cursor`, `has_more`, dan `reset`. Kirim `next_cursor` sebagai query `cursor` untuk meneruskan, atau gunakan `tail=true` tanpa cursor untuk membuka bagian terakhir. API membaca log dalam blok maksimal 32 KiB dan memakai identitas file serta byte di sekitar cursor untuk mengenali penggantian atau pemotongan log. Jika cursor kedaluwarsa, API mengembalikan `reset: true` dan memulai lagi dari awal. ID atau artefak tak dikenal mendapat 404, cursor cacat mendapat 422, dan kegagalan akses penyimpanan mendapat 503. Skema respons dapat dibuka dari `/docs` pada layanan API.

Artefak yang ditawarkan mencakup checkpoint, hasil training, metrik, konfigurasi augmentasi efektif, serta berkas indeks/kelas Detect dari direktori `PROJECT/detections` yang tercatat di job. File dan direktori artefak diperiksa di bawah root yang diizinkan, termasuk penolakan symlink di dalam volume. Snapshot yang memuat lokasi dataset, manifest, perintah utility, dan direktori hasil Reformat di luar volume tetap tersedia lewat jalur server yang sudah ada. Pesan status dan log menyaring pola kredensial umum dan lokasi absolut sebelum dikirim ke browser. Daftar unduhan memakai artefak yang dimiliki tim operator.

**Hasil verifikasi lokal.**

| Perintah | Hasil |
|---|---|
| `python -m pytest -q` | Koleksi otomatis menjangkau `Lib/site-packages` di root Windows dan berhenti dengan 51 error koleksi. Saat dibatasi ke `tests`, Python default masih kehilangan Textual dan Albumentations. |
| `& ./.tmp-augmentation-venv/Scripts/python.exe -c 'import sys,pytest; from pathlib import Path; sys.path.append(str(Path.cwd() / ''Lib/site-packages'')); raise SystemExit(pytest.main([''-q'', ''tests'', ''--ignore=tests/test_web.py'']))'` | 95 lulus dan 17 subtes lulus dalam environment ML lokal, dengan jalur Textual ditempatkan setelah paket ML. |
| `python -m pytest -q tests/test_run_layout.py tests/test_projects.py tests/test_web.py tests/test_training_app.py tests/test_utility_jobs.py tests/test_split_policy.py` | 33 lulus dan 11 subtes lulus. |
| `python -m pip check` dan `python -m pytest -q tests/test_web.py` di virtualenv web baru | Dependensi konsisten dan tujuh tes API lulus, termasuk penolakan junction Windows ke luar root. |
| `powershell -NoProfile -ExecutionPolicy Bypass -File tests/test_upload_dataset.ps1` | Empat skenario lulus. Execution policy diterapkan pada proses tes itu. |
| `npm --prefix web run build` | TypeScript dan build produksi Vite lulus. |
| `$env:YOLO_TEST_BROWSER='chrome'; npm.cmd --prefix web test` | Tiga skenario Playwright lulus. Browser membuka identitas yang bertabrakan dan run legacy lewat API ke filesystem, mengunduh checkpoint, memulihkan koneksi, dan menguji keyboard, fokus, lebar 375 px serta reflow setara 200% pada viewport 640 px. Pemeriksaan axe lulus pada riwayat desktop dan detail sempit. |

**Batas verifikasi.** Panduan [setup web](../SETUP.md#web-baca-saja-fase-1) menjalankan fixture pada loopback. Windows lokal membuktikan kontrak API, akses filesystem, direct link, dan pemulihan browser. tmux dan CUDA tidak tersedia di environment itu. Platform masih perlu memverifikasi versi dan kapasitas host Linux pilot, origin internal dan fallback tautan langsung, autentikasi operator/TLS termasuk artefak, akun serta mount baca-saja untuk output, dan kemampuan API melihat sesi tmux worker pada akun yang dipilih. Gunakan proyek pilot terisolasi untuk job GPU, lalu cek status/log dan unduhan sesudah API direstart ketika worker tetap aktif.

## Hasil fase 2

Backend menggunakan proses CPU terpisah untuk inspeksi dan SQLite lokal untuk identitas impor. Aplikasi mengimplementasikan operasi inti tus yang diperlukan browser. Potongan yang diterima dipersistenkan sebelum offset bertambah. Publikasi menggunakan rename pada volume dataset yang sama dan menyimpan `import-report.json`. Retry untuk unggahan atau publikasi yang sama mengembalikan hasil yang sudah tercatat. [Protokol tus](https://tus.io/protocols/resumable-upload).

Pengujian browser memverifikasi CVAT dari folder, COCO polygon dari ZIP yang kehilangan respons sesudah PATCH, serta resume setelah reload. Pengujian backend mencakup format dan split, penolakan anotasi yang tidak dapat dipertahankan, konflik nama, offset bersamaan, kegagalan penyimpanan offset, dan validasi arsip. Loader CPU Ultralytics 8.4.118 memuat train/val dari lima kombinasi format/task. [Setup dan uji fase 2](../SETUP.md#impor-dataset-web-fase-2).

Pilot Linux masih perlu mengukur kapasitas ZIP/disk, retensi inspeksi yang ditinggalkan, konfigurasi proxy/TLS, dan perilaku restart unit terhadap proses inspeksi. Batas awal ZIP 2 GiB, hasil ekstraksi 8 GiB, dan 100.000 entri bisa dikonfigurasi.

## Fase 3 · Studio augmentasi

Halaman `/preview` membuka dataset terbit dan memilih sampel hanya dari split train. Draf parameter disimpan di browser. Operator dapat membandingkan satu efek dengan resep utuh, meninjau perubahan, dan menyimpan resep sebagai preset bernama baru.

Proses preview memakai executable dari `YOLO_WEB_PREVIEW_PYTHON`, berjalan di CPU, dan mengembalikan dua frame beserta koordinat anotasi. Graph augmentasi memakai transformasi dataloader Ultralytics sebelum langkah format target. Untuk Mosaic, preview mengisi buffer yang deterministik berdasarkan seed. Training mengisi buffer lewat urutan batchnya. Respons membawa seed, konteks epoch, versi library, identitas resep, dan daftar sumber komposisi agar hasil dapat ditelusuri. [Setup preview](../SETUP.md#preview-augmentasi-fase-3).

## Fase 4 · Training dan Detect

Halaman `/jobs` menggabungkan pemilihan proyek, konfigurasi dan konfirmasi untuk Training dan Detect. Studio dapat mengirim resep dan seed ke draf training. API menyimpan operasi di `.web-jobs/` pada root output. Retry memakai identitas permintaan yang sama. Proses persiapan memakai Python ML dari `YOLO_WEB_WORKER_PYTHON` sebelum menjalankan worker tmux. Run dapat dibuka begitu proses persiapan mengembalikan identitas run.

Detail run mengikuti status dan ketersediaan checkpoint untuk tindakan stop/resume. Detail Training menampilkan resep serta kandidat dan pilihan auto-tune bila tersedia. Tindakan **Gunakan di Detect** mengirim identitas run lengkap melalui parameter `checkpoint_run`. Formulir mencocokkan identitas dengan katalog checkpoint proyek sebelum mengaktifkan konfirmasi. Setelah Detect selesai, worker web mengarsipkan hasil sebagai `cvat.zip` dan detail run menyediakan unduhan. [Setup fase 4](../SETUP.md#training-dan-detect-fase-4).

## Status penerimaan fase 0–5

| Fase | Bukti lokal | Syarat yang masih terbuka |
|---|---|---|
| 0 · Baseline | Pemetaan entry point, lifecycle, dan fixture regresi tercatat. | Catat versi runtime, mount, dan akun layanan host target. |
| 1 · Riwayat | Browser membuka dua `run_001` dari stage berbeda serta run layout lama, mengunduh checkpoint, dan pulih setelah koneksi putus. | Uji origin internal, akses operator dan artefak, TLS, serta restart layanan saat worker aktif. |
| 2 · Impor | Folder, ZIP resumable, konversi, validasi, dan pembacaan oleh loader tercakup. Fixture ENOSPC saat ekstraksi membuktikan pembersihan staging, ketiadaan publikasi parsial, dan retry dari unggahan yang sama. | Uji batas kapasitas volume dan pemulihan transfer lewat proxy pada host target. |
| 3 · Studio augmentasi | Renderer CPU memeriksa transformasi resep dan efek tunggal, geometri, label, dan Mosaic. | Bandingkan hasil dengan dataloader, uji tugas dengan operator, dan dukung inspeksi sampel dataset gabungan beserta asalnya. Preview saat ini memilih dataset dari root dataset terbit. |
| 4 · Training dan Detect | Siklus fine-tune, stop/resume dan unduhan CVAT tercakup dengan worker simulasi. Fixture restart API menguji rekonsiliasi sebelum dan sesudah tmux menerima job tanpa pengiriman kedua. | Jalankan training, tuning, dan ekspor Detect di host target. Penggantian nama tampilan dataset masih melalui TUI. |
| 5 · Pilot dan peralihan | Paket systemd/Nginx, smoke test, backup SQLite, panduan pemulihan artefak, dan rollback tersedia. Ubuntu WSL membuktikan isolasi proses saat restart/stop web dan perilaku reverse proxy pada origin TLS lokal. | Terapkan konfigurasi di host target. Buktikan alur GPU sampai CVAT, pemulihan dan rollback dengan data pilot, serta kapasitas dan kegunaan. Pemensiunan TUI mengikuti penerimaan pilot. |

Sebelum perubahan paket pilot, regresi environment ML dan web/CLI menghasilkan 135 tes dan 17 subtes lulus. Koleksi dibatasi pada direktori `tests` agar paket lokal di `Lib/site-packages` tidak ikut dikoleksi. Browser memakai fixture lokal Windows untuk riwayat, impor, augmentasi CPU, dan kontrol worker simulasi.

## Paket pilot fase 5

Setelan pilot ada di [runbook deployment](../deploy/web/README.md). `yolo-tmux.service` memiliki socket `/run/yolo-tmux/worker.sock`. `yolo-web.service` mengarahkan runner ke socket itu melalui `YOLO_WEB_TMUX_SOCKET`. Client yang dikonfigurasi memakai `-S` dan `-N` untuk menolak fallback ke server tmux lain. Setelan CLI lama berlaku ketika variabel socket tidak disetel. Restart API mempertahankan job yang sudah dipindahkan ke tmux. Operasi yang masih menyiapkan job direkonsiliasi dari penanda run dan status setelah API kembali.

Di Ubuntu WSL, unit lolos `systemd-analyze verify` dengan path Python WSL pada salinan unit. Unit sementara pada systemd 259 dan tmux 3.6 membuktikan PID server dan pane job tetap saat unit web dummy direstart atau dihentikan. Saat socket worker hilang, runner tmux tidak berpindah ke server lain. `nginx -t` dan uji HTTPS lokal dengan Nginx 1.28.3 membuktikan auth untuk UI/API/aset/artefak, fallback SPA, penolakan Origin yang tidak cocok, dan batas 8 MiB per PATCH. SQLite backup memuat transaksi yang sudah commit dari WAL aktif dan lulus `PRAGMA integrity_check` pada salinan. Bukti lokal ini mendahului deployment pilot.

Regresi paket pilot lulus dengan 142 tes Python dan 17 subtes dari `tests/`, build TypeScript/Vite, serta 7 skenario Playwright di Microsoft Edge. Training dan Detect dalam regresi browser memakai worker simulasi.
