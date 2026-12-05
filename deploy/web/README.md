# Pilot web YOLO di Linux on-prem

Paket pilot memakai Nginx, `yolo-web.service` untuk Uvicorn, dan `yolo-tmux.service` untuk worker. Nginx melayani bundle dan API pada satu origin HTTPS. Uvicorn mendengarkan di `127.0.0.1:8000`. Kedua unit berjalan sebagai `yolo` dan memakai socket tmux privat. Worker yang sudah masuk sesi tmux berjalan dalam cgroup unit tmux saat unit web direstart. Persiapan job dan inspeksi impor yang masih berada dalam cgroup API dapat terputus dan harus diperiksa setelah restart.

## Siapkan server dan rilis

1. Catat versi OS, systemd, Nginx, tmux, Python, driver GPU, PyTorch dan CUDA. Gunakan systemd yang mendukung `Type=exec` dan tmux ≥ 3.2a yang mendukung `-D` dan `-N`. Sediakan dua virtualenv Linux dengan Python 3.10 atau yang lebih baru. Gunakan Node sesuai `web/package.json` di mesin build. [Manual tmux 3.2a](https://raw.githubusercontent.com/tmux/tmux/3.2a/tmux.1) · [Panduan kill mode systemd](https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html)
2. Dari checkout rilis, jalankan `npm ci --prefix web` dan `npm run build --prefix web`. Siapkan direktori rilis berversi di `/opt/yolo-pipeline/releases/<versi>` berisi sumber aplikasi, konfigurasi dan skrip repo, serta `web/dist`. Catat commit sumber dan simpan rilis sebelumnya. Arahkan `/opt/yolo-pipeline/current` ke rilis tersebut. Direktori kode dan bundle harus bisa dibaca `yolo` dan bundle harus bisa dibaca akun Nginx.
3. Siapkan akun sistem `yolo` dengan grup `yolo` dan direktori home untuk cache runtime ML. Jika memakai akun atau jalur lain, sesuaikan kedua unit, environment, `RequiresMountsFor`, dan root Nginx. Pakai proyek serta salinan dataset pilot yang terisolasi. `output/`, `datasets/`, dan `presets/` harus bisa ditulis `yolo`. `imports/` dan `weights/` cukup bisa dibaca `yolo`. Gunakan `findmnt -T` pada setiap root untuk memeriksa volume yang terpasang. Simpan sumber impor dan model yang dipercaya operator pada volume yang sesuai. Jangan memindahkan volume atau mengganti Python ML saat job aktif.
4. Isi `/opt/yolo-pipeline/venv-web` dari `requirements-web.txt`. Siapkan `/opt/yolo-pipeline/venv-ml` dari environment training on-prem yang kompatibel dengan driver host. Jalankan `python -m pip check` di kedua environment dan `python scripts/check_augmentations.py` dari root rilis dengan Python ML. Letakkan checkpoint pilot di root weights terkonfigurasi. Jika menguji pilihan pretrain bawaan, sediakan model YOLO yang dipilih dari sumber tepercaya di direktori rilis sebelum launch supaya runner dapat membukanya dari working directory.
5. Salin preset yang dibutuhkan dari `configs/presets/` ke direktori preset persisten dengan izin tulis akun layanan. Siapkan `/etc/yolo-pipeline/web.env` dari `web.env.example`. Pertahankan root output, dataset, dan preset ketika mengganti versi. SQLite dan staging impor mengikuti root tersebut. Batas ZIP awal 2 GiB, hasil ekstraksi 8 GiB, dan 100.000 entri merupakan nilai pilot untuk dievaluasi dari pengukuran.

## Instal satu origin HTTPS

Jalankan perintah berikut dari root rilis server setelah akun, volume, sertifikat, virtualenv, dan bundel siap. Pada instalasi awal buat direktori konfigurasi beserta file autentikasi. Gunakan `htpasswd -B` tanpa `-c` untuk menambah operator ke file yang sudah ada. Atur kepemilikan grup dan mode file agar hanya root serta worker Nginx yang dapat membaca hash password. Sertifikat harus cocok dengan hostname internal dan dipercaya oleh browser operator.

```bash
sudo install -d -m 0755 /etc/yolo-pipeline
sudo install -m 0600 deploy/web/web.env.example /etc/yolo-pipeline/web.env
sudoedit /etc/yolo-pipeline/web.env
sudo htpasswd -cB /etc/yolo-pipeline/operators.htpasswd nama-operator
# Ganti www-data jika grup worker Nginx pada host berbeda.
sudo chgrp www-data /etc/yolo-pipeline/operators.htpasswd
sudo chmod 0640 /etc/yolo-pipeline/operators.htpasswd
sudo install -m 0644 deploy/web/yolo-tmux.service deploy/web/yolo-web.service /etc/systemd/system/
sudo install -m 0644 deploy/web/nginx.conf /etc/nginx/conf.d/yolo-pipeline.conf
sudoedit /etc/nginx/conf.d/yolo-pipeline.conf
sudo systemd-analyze verify /etc/systemd/system/yolo-tmux.service /etc/systemd/system/yolo-web.service
sudo nginx -t
sudo systemctl daemon-reload
sudo systemctl enable --now yolo-tmux.service yolo-web.service
sudo systemctl enable --now nginx.service
sudo systemctl reload nginx.service
```

Ganti **semua** kemunculan `yolo-pilot.example.internal`, termasuk bentuk dengan titik yang di-escape pada aturan Origin. Arahkan Nginx ke sertifikat dan key host. Template memakai autentikasi Basic di HTTPS sebagai konfigurasi pilot. Terapkan autentikasi pada HTML, aset, API, unggahan dan unduhan. Nginx memeriksa Origin untuk metode yang mengubah data dan tidak mengirim header Authorization ke Uvicorn. Integrasi automasi yang memanggil mutasi lewat proxy harus mengirim header `Origin` dengan origin HTTPS yang sama. Proxy mengalirkan potongan tus hingga 8 MiB dan mempertahankan fallback untuk tautan SPA. [Dokumentasi proxy Nginx](https://nginx.org/en/docs/http/ngx_http_proxy_module.html)

## Periksa smoke test dan kesehatan

```bash
python3 deploy/web/smoke.py https://yolo-pilot.example.internal --user nama-operator
# Untuk CA internal, tambahkan --ca-file /path/ke/ca.pem.
# Untuk detail run, tambahkan --run-id ID_dari_URL_run.
# Pada host, tambahkan --ml-python /opt/yolo-pipeline/venv-ml/bin/python.
sudo -u yolo tmux -S /run/yolo-tmux/worker.sock -N list-sessions
sudo journalctl -u yolo-web.service -u yolo-tmux.service -n 80 --no-pager
```

Gunakan akun `yolo` ketika menguji CUDA di host agar izin GPU yang diuji sama dengan worker. Smoke test meminta password secara interaktif. Periksa `GET /api/v1/health` lewat origin yang terproteksi untuk status koneksi tmux dan `free_bytes` pada volume output/dataset. Status `reachable` menunjukkan server tmux merespons, termasuk saat kosong. Status job tetap diperiksa di detail run. Gunakan `nvidia-smi` untuk melihat driver/GPU dan `df -h` serta `df -i` pada volume untuk mengukur ruang dan inode. Rekam versi yang benar-benar dipakai.

## Jalankan penerimaan di proyek pilot

| Skenario | Bukti yang dicatat |
|---|---|
| Akses dan histori | Smoke test lulus. Buka run historis dan dua run bernomor sama dari stage berbeda. Pastikan log dan unduhan berasal dari run yang dipilih. |
| Impor dan transfer | Impor folder dan ZIP, putuskan transfer lalu lanjutkan berkas yang sama. Catat jumlah gambar, ukuran ZIP, disk puncak, waktu impor dan pemulihan. Uji keterbatasan ruang ekstraksi pada volume uji terpisah. Publikasi yang gagal tidak menambah dataset. |
| Studio | Gunakan preset malam. Bandingkan sampel yang sama dengan dan tanpa motion blur, lalu ubah gamma. Catat waktu preview, versi dataloader, dan resep yang ikut ke draf training. |
| Worker nyata dan restart | Jalankan fine-tune berukuran kecil memakai GPU. Catat URL run, identitas sesi, dan PID worker. Putuskan browser, restart **hanya** `yolo-web.service`, lalu buka URL yang sama. Pastikan sesi/PID sama dan log bertambah. Minta stop setelah checkpoint, lanjutkan run, jalankan Detect, lalu buka paketnya di CVAT. |
| Regresi tambahan | Uji pretrain, segmentasi, dan auto-tune di proyek terisolasi. Catat pemulihan operasi persiapan, hasil setelah stop/resume, dan paritas output CLI. Uji fungsi browser bersama operator. |
| Rollback | Gunakan rilis web sebelumnya dan buktikan job tmux yang aktif, log, checkpoint, serta dataset tetap tersedia. Catat durasi pemulihan dan temuan sebelum cutover. |

Saat uji restart, gunakan `sudo systemctl restart yolo-web.service` dan periksa `systemctl status` untuk kedua unit. Restart atau stop `yolo-tmux.service` menghentikan worker dan hanya dilakukan setelah job dikuras. Jika unit tmux gagal, periksa job yang terdampak dan pulihkan tmux dahulu sebelum menjalankan `sudo systemctl start yolo-web.service`. Gunakan [PRD §9](../../docs/PRD-refaktor-web.md#9-uji-penerimaan-dan-keputusan-rilis) sebagai keputusan rilis. Simpan hasil pilot beserta versi fixture, tanggal, penguji, dan tautan run. Pakai hasil pengukuran untuk menetapkan batas transfer dan kapasitas produksi.

## Backup dan pemulihan

Ambil salinan SQLite per database dengan API backup SQLite saat API hidup atau mati. Setiap salinan diverifikasi dengan `PRAGMA quick_check`. Salinan online per database berguna untuk diagnosis dan tidak mengikat metadata ke berkas staging serta artefak pada saat yang sama. Untuk backup pemulihan penuh, kuras inspeksi, transfer, dan job aktif. Hentikan unit web supaya berkas pada root konsisten, buat cadangan, lalu hidupkan lagi unit web. [SQLite Online Backup API](https://www.sqlite.org/backup.html)

Contoh setelah volume tenang, dengan path default dan `/mnt/backup/yolo` pada volume backup terpisah:

```bash
(
set -eu
backup_dir="/mnt/backup/yolo/pilot-$(date -u +%Y%m%dT%H%M%SZ)"
sudo mkdir -m 0700 "$backup_dir"
sudo systemctl is-active --quiet yolo-web.service
sudo systemctl stop yolo-web.service
trap 'sudo systemctl start yolo-web.service' EXIT
sudo /opt/yolo-pipeline/venv-web/bin/python /opt/yolo-pipeline/current/deploy/web/backup-db.py \
    /srv/yolo-pipeline/output /srv/yolo-pipeline/datasets "$backup_dir/sqlite"
sudo tar --acls --xattrs --numeric-owner -cpf "$backup_dir/data.tar" \
    -C /srv/yolo-pipeline output datasets presets imports weights
sudo tar --acls --xattrs --numeric-owner -cpf "$backup_dir/config.tar" \
    -C /etc yolo-pipeline nginx/conf.d/yolo-pipeline.conf \
    systemd/system/yolo-web.service systemd/system/yolo-tmux.service
sudo sh -c 'cd "$1" && sha256sum data.tar config.tar > SHA256SUMS' sh "$backup_dir"
)
```

Simpan identitas rilis di lokasi backup. Lindungi arsip konfigurasi karena memuat material autentikasi dan key TLS bila tersimpan di direktori tersebut. Jalankan `sha256sum -c SHA256SUMS` dari direktori backup, lalu ekstrak arsip tepercaya ke direktori uji yang kosong. Verifikasi integritas SQLite dan cocokkan isi checkpoint, label/split, paket CVAT, serta laporan impor yang dipilih. Pulihkan output, dataset, dan staging bersama. Snapshot run dapat memuat path absolut, sehingga pemulihan operasional perlu mengembalikan mount dan path semula. Simpan volume lama sampai smoke test pemulihan lulus.

## Rollback rilis dan peralihan operator

Jika pilot perlu dihentikan, stop `yolo-web.service` untuk menutup aksi baru. Biarkan `yolo-tmux.service` dan rilis yang sedang dipakai worker tetap berjalan. Catat semua run aktif beserta identitas lengkapnya. Untuk rollback web, pilih rilis sebelumnya yang kompatibel dengan state volume, ganti symlink `current` secara atomik, lalu verifikasi dan hidupkan kembali web.

```bash
sudo systemctl stop yolo-web.service
# Ganti VERSION_SEBELUMNYA dengan direktori rilis yang telah diuji.
sudo ln -s /opt/yolo-pipeline/releases/VERSION_SEBELUMNYA /opt/yolo-pipeline/current.rollback
sudo mv -T /opt/yolo-pipeline/current.rollback /opt/yolo-pipeline/current
sudo nginx -t
sudo systemctl start yolo-web.service
```

Bila unit atau proxy juga berubah, pulihkan konfigurasi web yang kompatibel dari arsip, jalankan `daemon-reload` dan tes Nginx sebelum mengaktifkan web. Pertahankan konfigurasi tmux sampai job aktif selesai. Bila perlu kembali ke TUI, gunakan instalasi CLI sebelumnya dengan `YOLO_APP_OUTPUT` ke root output yang sama. Untuk memeriksa sesi pilot, gunakan akun `yolo` dan `tmux -S /run/yolo-tmux/worker.sock -N`. Runner yang mendukung konfigurasi pilot memakai `YOLO_WEB_TMUX_SOCKET=/run/yolo-tmux/worker.sock`. Bila runner CLI lama memakai socket default, tunggu job pilot selesai sebelum meluncurkan pekerjaan baru. Uji pembacaan run yang dibuat selama pilot. Rollback kode memakai data yang sudah ada.

Setelah pilot disetujui, jadikan URL internal titik masuk operator. Pensiunkan launcher dan dependensi TUI setelah audit pemanggil. Pertahankan CLI internal yang dipakai runner untuk menjalankan worker.
