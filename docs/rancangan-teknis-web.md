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
| Transfer ZIP | tus-js-client di browser dan tusd dengan file storage di server | Platform dan Backend mengintegrasikan upload resumable di staging. Offset terkonfirmasi menjadi dasar resume. Backend mengaitkan upload lengkap dengan satu impor sebelum publikasi. |
| Deployment | Nginx, systemd, Uvicorn dan tusd | Platform menyajikan aset, API dan upload melalui origin internal yang sama. Identitas operator diperiksa pada seluruh rute, termasuk upload dan akses artefak. Gunakan mekanisme autentikasi internal yang tersedia dan uji pada pilot. |
| Pengujian | pytest, HTTPX/FastAPI TestClient, Playwright | QA memakai fixture dataset dan run sementara untuk tes domain, kontrak API dan browser. Verifikasi GPU/tmux dilakukan pada Linux target. |

Referensi implementasi: [FastAPI dan OpenAPI](https://fastapi.tiangolo.com/features/), [Vite](https://vite.dev/guide/), [protokol upload tus](https://tus.io/protocols/resumable-upload), [Playwright](https://playwright.dev/docs/intro).

## Batas proses dan data

Browser → Nginx → API → layanan aplikasi → worker. Nginx juga melayani bundle web dan meneruskan upload ke tusd sesudah pemeriksaan akses. Web dapat dibangun di mesin build. API menjalankan pekerjaan metadata singkat. Operasi yang memindai dataset, menggabungkan file, atau menjalankan model diserahkan ke proses kerja dengan identitas yang dapat dipantau. Import modul ML yang berat dilakukan pada proses yang membutuhkannya.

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

**Contoh konflik.** Dua tab mengirim launch yang sama. Backend mereservasi `Idempotency-Key` dan hash payload dalam transaksi SQLite sebelum memulai persiapan. Kunci dan isi identik mengembalikan operasi yang sudah tercatat. Kunci yang dipakai ulang dengan isi berbeda menghasilkan 409. Jika worker aktif menguasai runner, tampilkan status sibuk. Setelah restart, rekonsiliasi operasi yang tertunda dengan direktori run atau sesi worker memakai ID korelasi yang disimpan saat alokasi. QA menyimulasikan proses mati di antara alokasi run dan penyimpanan hasil. Lock worker tetap menentukan akses GPU.

**Contoh kegagalan validasi.** Untuk COCO multipart yang belum dapat dipertahankan, respons inspeksi memuat kode masalah, file, ID objek dan alasan. Permintaan publish terhadap hasil itu ditolak. Untuk input API keliru gunakan 422, aset tak ditemukan 404, konflik state 409, dan batas transfer 413. UI memetakan error ke field atau objek yang bisa diperbaiki. Publikasi menggunakan staging dan rename atomik pada filesystem yang sama.

## Serah terima implementasi

- **Fase 0–1:** Lead dan Platform cek versi runtime host, mekanisme autentikasi, lokasi volume, pemisahan proses web/worker dan akses TLS. Backend menyerahkan contoh OpenAPI untuk satu run baru, satu run legacy, dan log per cursor. Frontend dan QA membuktikan detail dapat dimuat ulang dari tautan langsung.
- **Fase 2:** ML menyerahkan fixture dan hasil konversi yang diharapkan. Backend menyerahkan kontrak inspeksi/publikasi. Platform menguji timeout proxy, resume tus, cleanup staging dan ruang disk saat ZIP terkompresi serta hasil ekstraksi ada bersamaan.
- **Fase 3–4:** ML menyerahkan fixture gambar dan label untuk preview ber-seed. Backend mendemonstrasikan retry launch dan rekonsiliasi setelah restart. QA membandingkan preview dengan dataloader serta menguji stop/resume dan Detect lewat browser.
- **Fase 5:** Platform menyerahkan unit layanan, konfigurasi proxy, prosedur backup SQLite dan artefak, serta rollback yang menjaga job aktif. Lead mencatat versi stack yang benar-benar digunakan dan hasil smoke test CLI, browser, GPU dan tmux. Batas ZIP dan konkurensi preview mengikuti hasil pengukuran pilot.
