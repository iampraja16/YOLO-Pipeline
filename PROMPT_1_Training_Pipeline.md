# PROMPT — Training Pipeline: Model Deteksi & Segmentasi Pothole (Industrial-Grade)

## Role

Anda adalah machine learning engineer senior yang berspesialisasi di computer vision untuk deployment edge/embedded. Bangun sebuah training pipeline yang production-grade, reproducible, dan terdokumentasi — bukan notebook eksperimen sekali pakai. Kode yang dihasilkan akan dipakai berulang kali oleh tim untuk retraining setiap ada data baru, jadi harus modular, config-driven, dan mudah di-audit.

## Konteks Proyek

Sistem yang sedang dibangun adalah pothole detection untuk jalan tol, dipasang di kendaraan bergerak (60–100 km/jam), dengan output akhir berupa deteksi lubang beserta klasifikasi severity (low <75cm, medium 75-100cm, high >100cm berdasarkan diameter). Model ini akan di-deploy di NVIDIA Jetson Orin NX dengan kamera depth (ZED X).

## Prinsip Desain yang WAJIB Dipegang

1. **Model HANYA dilatih untuk satu tugas: deteksi + segmentasi mask lubang jalan (1 class: "pothole").** Severity classification (low/medium/high) BUKAN target training model — severity dihitung terpisah secara deterministik dari kontur mask + depth map di tahap post-processing/inference, bukan dipelajari oleh neural network. Jangan buat 3 class terpisah (pothole-low/medium/high) di dataset atau model head.
2. Boleh menambahkan class negatif tambahan (opsional, direkomendasikan) untuk mengurangi false positive: `manhole_cover`, `patch_tambalan`, `oil_stain`, `shadow_artifact` — ini untuk membantu model membedakan lubang sungguhan dari objek yang mirip secara visual, bukan untuk severity.
3. Output model harus berupa **segmentation mask**, bukan bounding box saja — presisi kontur langsung menentukan akurasi kalkulasi diameter di tahap downstream.
4. Semua keputusan desain harus reproducible: seed fixed, versi library dikunci, config di-log otomatis per eksperimen.

## 1. Struktur Dataset & Skema Anotasi

- Format anotasi: YOLO segmentation format (polygon per instance), kompatibel dengan Ultralytics YOLO training format.
- Buat skrip validasi dataset yang jalan sebelum training dimulai (`scripts/validate_dataset.py`), mengecek:
  - Setiap file gambar punya file label yang sesuai (tidak ada orphan file).
  - Polygon valid (tidak self-intersecting, minimal 3 titik, koordinat dalam rentang 0-1).
  - Distribusi class (deteksi imbalance ekstrem, warning jika class negatif < 5% dari total).
  - Resolusi gambar konsisten dengan config training (1920x1080 / 2K sesuai sumber ZED X).
- Buat skrip konversi (`scripts/convert_annotations.py`) yang bisa menerima input dari format umum (COCO JSON, Roboflow export) dan mengubahnya ke format YOLO-seg, karena kemungkinan besar anotasi awal dilakukan di platform seperti Roboflow/CVAT.
- Dataset manifest: buat file `dataset_manifest.yaml` yang mencatat versi dataset, jumlah gambar per split, checksum (hash) folder data, dan sumber data (nama ruas tol, tanggal pengambilan, kondisi cuaca/pencahayaan) — untuk traceability.
- **Data versioning**: integrasikan DVC (Data Version Control) atau tooling setara untuk melacak versi dataset secara formal, bukan hanya manifest manual. Ini memungkinkan rollback ke versi dataset tertentu (mis. "dataset v3 sebelum penambahan data ruas Cipularang") dan mengaitkan setiap eksperimen training ke versi dataset persis yang dipakainya — penting untuk audit ketika ada pertanyaan "model versi X dilatih dengan data apa".
- **Metadata kondisi per gambar**: pastikan setiap gambar/segmen data punya tag kondisi eksplisit (siang/malam/senja, kering/basah/hujan, jenis ruas) tersimpan di manifest atau sebagai kolom terpisah — ini dibutuhkan nanti untuk stratified evaluation (lihat bagian Metrik Evaluasi), jadi harus dikumpulkan dari awal, bukan ditambahkan belakangan.

## 2. Data Preprocessing

- Resize/letterbox ke resolusi input model (buat ini configurable, default 640x640 atau sesuai hasil ablation resolusi vs akurasi vs FPS — jangan hardcode).
- Normalisasi sesuai kebutuhan backbone yang dipakai.
- **Penting**: dokumentasikan preprocessing pipeline ini secara eksplisit dalam file terpisah (`preprocessing_config.yaml`) karena preprocessing di training HARUS identik persis dengan preprocessing yang dipakai nanti di inference pipeline Jetson — mismatch preprocessing adalah sumber bug paling umum antara training dan deployment. Ekspor config ini bersama model checkpoint.

## 3. Augmentasi

Implementasikan menggunakan Albumentations. Augmentasi WAJIB mencakup:
- **Motion blur sintetis** dengan intensitas bervariasi, mensimulasikan kecepatan kendaraan 60-100 km/jam (parameterkan kernel size/direction agar bisa di-tune).
- Variasi cuaca: simulasi hujan, kabut ringan.
- Variasi pencahayaan: brightness/contrast/gamma jitter, simulasi silau (glare) dan kondisi malam/low-light.
- Random horizontal flip (pastikan tidak mengubah semantik lubang — aman untuk flip).
- **Batasi** augmentasi yang mendistorsi geometri (rotasi ekstrem, shear besar, aggressive perspective warp) — karena bentuk dan proporsi lubang harus tetap representatif untuk task pengukuran diameter downstream. Rotasi kecil (±10-15°) dan scale jitter moderat masih boleh.
- Buat augmentasi ini dapat di-toggle per eksperimen via config, dan sertakan skrip visualisasi (`scripts/visualize_augmentations.py`) untuk sanity-check hasil augmentasi sebelum training penuh dijalankan.

## 4. Arsitektur Model & Metodologi Ablation

Bangun pipeline eksperimen yang mendukung ablation study sistematis, bukan hanya satu run:

1. **Baseline candidates**: siapkan pipeline yang bisa switch antara YOLO11n-seg dan YOLO26n-seg (via Ultralytics API) sebagai starting point.
2. Siapkan struktur kode yang memungkinkan penambahan modul custom secara modular dan diukur incremental:
   - DSConv (Dynamic Snake Convolution) — untuk sensitivitas kontur tak beraturan.
   - SimAM (parameter-free attention).
   - GhostConv + VoVGSCSPC — untuk efisiensi komputasi di backbone/neck.
   - LEDH (lightweight detection head untuk P2/small-object branch) — opsional jika target mendeteksi lubang dari jarak jauh jadi prioritas.
3. Setiap kombinasi modul harus dijalankan sebagai eksperimen terpisah dan tercatat otomatis di experiment tracker (lihat bagian 12) dengan metrik: precision, recall, mAP@50, mAP@50-95, jumlah parameter, FLOPs, dan **FPS terukur di target hardware (atau simulasi terdekat)** — bukan hanya di GPU training.
4. Hasil akhir: buat tabel ablation otomatis (markdown/CSV) yang merangkum semua eksperimen, untuk mendukung keputusan pemilihan arsitektur final berdasarkan trade-off akurasi vs efisiensi, bukan berdasarkan mAP tertinggi semata.

## 5. Loss Function

- Kombinasikan loss lokalisasi standar (IoU-based, sesuai default Ultralytics) dengan **NWD (Normalized Wasserstein Distance) loss** sebagai loss tambahan yang lebih toleran terhadap kesalahan lokalisasi kecil pada objek kecil/jauh (bounding box dimodelkan sebagai distribusi Gaussian 2D). Ini kemungkinan memerlukan custom trainer/loss class yang extend dari trainer bawaan Ultralytics — riset implementasi referensi NWD loss (arXiv:2110.13389) sebelum implementasi.
- Loss segmentasi mask standar tetap dipakai untuk task segmentasi.
- Buat loss weighting configurable (alpha antara NWD dan IoU loss) sebagai hyperparameter yang bisa di-tune.

## 6. Knowledge Distillation (disarankan, implementasikan sebagai opsi)

- Latih dulu teacher model (varian lebih besar, mis. YOLO-s/m-seg) di seluruh dataset gabungan (public + lokal).
- Implementasikan distillation pipeline (logit-level + feature-level, mis. pendekatan BCKD + channel-wise distillation) untuk mentransfer knowledge dari teacher ke student model nano yang akan di-deploy.
- Ini harus jadi tahap opsional/terpisah dalam pipeline (flag `--use-distillation`), bukan wajib di setiap run, karena menambah kompleksitas training.

## 7. Hyperparameter Optimization

- Implementasikan automated HPO (direkomendasikan: Optuna, atau tool setara) untuk hyperparameter numerik yang tidak cocok ditentukan lewat ablation manual — terutama learning rate, weight decay, loss weighting (alpha antara NWD dan IoU loss di bagian 5), dan parameter augmentasi (intensitas motion blur, dsb).
- **Pisahkan dengan jelas mana yang diputuskan lewat ablation study terstruktur (bagian 4 — pilihan arsitektur/modul) dan mana yang diputuskan lewat HPO otomatis (hyperparameter numerik kontinu)** — jangan campur keduanya jadi satu proses, karena tujuannya beda: ablation untuk keputusan desain yang perlu dipahami manusia, HPO untuk optimasi numerik yang search space-nya terlalu besar untuk dicoba manual.
- HPO harus jalan di atas **fixed train/validation split** (sesuai protokol di bagian 9) yang sama untuk semua trial, dan hasil tiap trial tetap ter-log ke experiment tracker.
- Definisikan budget HPO yang jelas (jumlah trial atau waktu maksimum), jangan biarkan open-ended tanpa batas.

## 8. Strategi Training

- **Transfer learning wajib sebagai starting point**: pretrain/inisialisasi dari dataset publik (RDD2022, PothRGBD, atau dataset pothole publik lain di Roboflow Universe) sebelum fine-tuning ke data tol lokal.
- **Fine-tuning di data lokal wajib**, jangan andalkan model dari dataset publik saja untuk deployment — dokumentasikan proses ini dengan jelas sebagai dua tahap terpisah dalam pipeline: `pretrain/` dan `finetune/`.
- Hyperparameter (learning rate, batch size, epoch, optimizer) harus config-driven (YAML), bukan hardcoded di kode — nilai akhir yang dipakai adalah hasil dari HPO di bagian 7, bukan tebakan awal.
- Implementasikan early stopping berdasarkan validation mAP, dengan patience yang configurable.
- Set seed di semua library relevan (Python random, NumPy, PyTorch, CUDA) untuk reproducibility; dokumentasikan bahwa full determinism CUDA mungkin trade-off dengan speed, buat ini configurable.

## 9. Protokol Validasi & Split Data — KRITIS

- **Split dataset berbasis segmen geografis/ruas tol, BUKAN random split per gambar.** Implementasikan splitting logic yang secara eksplisit memisahkan berdasarkan identifier ruas/segmen (misal dari metadata GPS di filename atau manifest), sehingga train set dan validation/test set berasal dari ruas jalan yang berbeda sepenuhnya. Ini untuk mencegah data leakage dari frame-frame berdekatan yang sangat mirip, yang akan menggelembungkan akurasi validasi secara palsu.
- Buat argumen ini eksplisit dan tervalidasi di kode — beri warning/error jika terdeteksi kemungkinan leakage (misal filename dari ruas yang sama muncul di train dan test).
- Sertakan skrip evaluasi terpisah (`scripts/evaluate_on_holdout.py`) yang menjalankan model final di test set yang benar-benar belum pernah disentuh selama pengembangan.

## 10. Metrik Evaluasi

Selain mAP@50, mAP@50-95, precision, recall standar dari Ultralytics, implementasikan skrip evaluasi tambahan:
- **Skrip evaluasi kalkulasi severity** (`scripts/evaluate_severity_accuracy.py`): ambil mask prediksi dari test set yang punya ground truth pengukuran fisik manual, hitung diameter dari kontur mask + depth ground truth, bandingkan kelas severity hasil hitungan vs ground truth manual — hasilkan confusion matrix 3x3 (low/medium/high) dan distribusi error pengukuran (cm).
- **False positive rate report** khusus untuk class hard-negative (manhole, tambalan, dll) jika dipakai.
- **Stratified evaluation per kondisi** (`scripts/evaluate_stratified.py`): jangan hanya laporkan metrik agregat — pecah hasil evaluasi berdasarkan tag kondisi yang sudah dikumpulkan di manifest (siang/malam/senja, kering/basah/hujan, jenis ruas). Hasilkan tabel metrik (mAP, precision, recall) per kondisi, bukan satu angka gabungan. Ini krusial untuk safety-critical use case — model yang terlihat bagus secara agregat bisa jauh lebih lemah di kondisi malam/hujan, dan itu harus diketahui *sebelum* deployment, bukan setelah insiden di lapangan.
- **Error analysis / failure visualization** (`scripts/visualize_failures.py`): hasilkan laporan visual (grid gambar) untuk kasus false positive dan false negative dengan confidence tertinggi/terendah dari test set, dilengkapi metadata kondisi masing-masing kasus — untuk mendukung review manual oleh manusia sebelum model disetujui sebagai kandidat produksi. Jangan andalkan angka metrik saja tanpa inspeksi visual pada kasus gagal.
- Semua metrik ini harus di-log ke experiment tracker per eksperimen, bukan hanya dicetak ke console.

## 11. Export & Optimasi untuk Edge Deployment

- Skrip export (`scripts/export_model.py`) yang mengonversi model final: PyTorch → ONNX → TensorRT engine.
- Precision target: **FP16** (bukan INT8 sebagai default), sesuai temuan bahwa INT8 meningkatkan missed detection rate untuk use case ini. Sertakan opsi INT8 dengan kalibrasi sebagai eksperimen tambahan, bukan default produksi.
- Validasi numerik: pastikan output model TensorRT FP16 dibandingkan terhadap output PyTorch asli pada sample test set untuk memastikan tidak ada degradasi signifikan akibat konversi (buat toleransi error yang terdefinisi).
- Sertakan preprocessing_config.yaml dan model metadata (kelas, versi, tanggal training, hasil metrik) sebagai bagian dari deliverable export, bukan file model TensorRT saja.

## 12. Software Engineering Requirements (Industrial-Grade)

- **Config-driven**: semua parameter (path data, hyperparameter, augmentasi, arsitektur, loss weight) dikontrol via file YAML, bukan argumen CLI acak atau hardcoded value.
- **Experiment tracking**: integrasikan dengan tool seperti Weights & Biases atau MLflow — setiap run harus otomatis mencatat config, metrik, dan artifact (checkpoint, plot loss curve, confusion matrix) tanpa langkah manual.
- **Model card otomatis**: setiap model final yang dianggap kandidat produksi harus menghasilkan file `model_card.md` otomatis berisi ringkasan dataset, arsitektur, hasil metrik, hasil ablation, dan breakdown stratified evaluation per kondisi.
- **Struktur kode modular**: pisahkan `data/`, `models/`, `losses/`, `training/`, `evaluation/`, `export/`, `scripts/` sebagai package Python yang jelas, bukan satu file monolitik.
- **Unit test**: sertakan test untuk komponen yang bisa diuji tanpa GPU/data besar — misal loss function (NWD loss numerik), parsing anotasi, splitting logic (pastikan tidak ada leakage), preprocessing transform.
- **Logging terstruktur**: gunakan logging library standar (bukan print), dengan level INFO/WARNING/ERROR yang jelas, tersimpan ke file per run.
- **Dependency pinning**: `requirements.txt` atau `pyproject.toml` dengan versi terkunci, sertakan catatan versi CUDA/TensorRT yang kompatibel dengan target deployment (JetPack di Jetson Orin NX).
- **CI/CD regression gate**: implementasikan skrip gate (`scripts/regression_gate.py`) yang membandingkan metrik model kandidat baru (mAP, severity confusion matrix, stratified metrics) terhadap metrik model versi produksi saat ini yang tersimpan sebagai baseline. Model baru **tidak boleh lolos ke tahap export/deployment** jika performanya turun melebihi toleransi yang ditentukan (mis. mAP turun >1%, atau recall kelas "high" severity turun sama sekali — kelas langka ini butuh proteksi ekstra karena paling kritis dari sisi keselamatan). Integrasikan skrip ini sebagai langkah wajib sebelum `export_model.py` bisa dijalankan, baik manual maupun lewat CI pipeline (GitHub Actions/GitLab CI) jika tersedia.
- **README.md** yang menjelaskan cara menjalankan tiap tahap (validasi dataset, training, HPO, evaluasi, regression gate, export) dengan contoh command.

## 13. Portabilitas Environment — On-Premise Server & Google Colab

Pipeline ini harus bisa dijalankan bergantian di **on-premise server** (disk lokal persisten, kemungkinan multi-GPU, koneksi stabil) maupun **Google Colab** (disk ephemeral, session bisa terputus/timeout, umumnya single-GPU, akses storage lewat Google Drive/cloud). Jangan asumsikan salah satu environment sebagai default implisit — buat ini eksplisit configurable.

- **Environment profile terpisah**: buat file config per environment (`configs/environment/on_prem.yaml` dan `configs/environment/colab.yaml`) yang menyimpan hal-hal yang berbeda antar environment — base path data/checkpoint, backend storage DVC remote, backend experiment tracker, device config — dipilih lewat satu flag saat menjalankan skrip (mis. `--env colab`), bukan diketik ulang manual di banyak tempat.
- **Abstraksi path storage**: jangan hardcode path absolut yang cuma valid di satu environment (mis. `/content/drive/...` khusus Colab atau `/mnt/data/...` khusus server). Semua path dataset/checkpoint/output harus dibaca dari environment profile, dengan base path sebagai satu-satunya yang berbeda antar environment — sisanya (struktur subfolder) tetap sama.
- **Checkpoint resume yang robust — prioritas tinggi untuk Colab**: karena sesi Colab bisa terputus kapan saja (timeout, disconnect, batas durasi), training loop wajib bisa **resume dari checkpoint terakhir secara otomatis** tanpa kehilangan progress signifikan. Implementasikan:
  - Checkpoint disimpan berkala (interval epoch yang configurable, bukan hanya di akhir training).
  - Checkpoint disinkronkan ke storage yang bertahan meski instance/session mati — untuk Colab berarti Google Drive (via mount) atau cloud bucket, untuk on-prem cukup disk lokal.
  - Skrip training menerima flag `--resume` yang otomatis mendeteksi checkpoint terakhir dari path yang dikonfigurasi dan melanjutkan training, bukan memulai dari awal.
- **Experiment tracker cloud-native sebagai default**: rekomendasikan Weights & Biases (bukan MLflow dengan local file store sebagai default) justru karena sifatnya cloud-native — riwayat eksperimen tetap dapat diakses meski instance Colab sudah mati, tanpa perlu strategi sync manual tambahan. Jika tim tetap ingin MLflow untuk alasan lain, pastikan backend store-nya diarahkan ke server terpusat yang bisa diakses dari kedua environment, bukan file lokal.
- **DVC remote storage**: konfigurasi remote DVC harus dapat diakses dari kedua environment (mis. cloud storage seperti GCS/S3, atau network storage yang expose endpoint yang bisa diakses dari Colab). Jangan gunakan remote yang hanya bisa diakses dari jaringan internal on-prem, karena itu memutus konsistensi versi dataset saat pindah ke Colab.
- **Device/GPU config eksplisit**: parameter jumlah & index GPU (`device=0` untuk single-GPU seperti Colab, `device=0,1,2,3` untuk multi-GPU di server on-prem) harus configurable lewat environment profile atau CLI, dengan auto-fallback ke single-GPU/CPU jika environment tidak menyediakan yang diminta — jangan biarkan skrip crash keras hanya karena berpindah dari server 4-GPU ke Colab 1-GPU.
- **Setup script per environment**: sertakan skrip singkat (`scripts/setup_colab.sh` dan `scripts/setup_on_prem.sh`) yang menangani perbedaan setup awal (mis. mount Google Drive dan install dependency dari `requirements.txt` di Colab, vs asumsi environment sudah siap di server on-prem) — supaya onboarding di environment baru tidak perlu langkah manual yang tidak terdokumentasi.
- **Test portabilitas sebagai bagian dari validasi**: sebelum training run besar dijalankan di environment baru, jalankan smoke test singkat (beberapa batch/epoch kecil) untuk memvalidasi bahwa path, tracker, dan checkpoint resume berfungsi di environment tersebut — jangan baru ketahuan ada masalah konfigurasi setelah training berjalan berjam-jam.

## 14. Struktur Folder yang Diharapkan

```
pothole-training/
├── configs/
│   ├── data.yaml
│   ├── augmentation.yaml
│   ├── model_baseline.yaml
│   ├── model_ablation_*.yaml
│   ├── training.yaml
│   ├── hpo_search_space.yaml
│   ├── regression_gate_thresholds.yaml
│   └── environment/
│       ├── on_prem.yaml
│       └── colab.yaml
├── src/
│   ├── data/
│   ├── models/
│   ├── losses/
│   ├── training/
│   ├── hpo/
│   ├── evaluation/
│   └── export/
├── scripts/
│   ├── setup_on_prem.sh
│   ├── setup_colab.sh
│   ├── validate_dataset.py
│   ├── convert_annotations.py
│   ├── visualize_augmentations.py
│   ├── run_hpo.py
│   ├── evaluate_on_holdout.py
│   ├── evaluate_severity_accuracy.py
│   ├── evaluate_stratified.py
│   ├── visualize_failures.py
│   ├── regression_gate.py
│   └── export_model.py
├── tests/
├── requirements.txt
├── dataset_manifest.yaml
├── .dvc/                    ← tracking versi dataset
└── README.md
```

## Yang TIDAK Boleh Dilakukan

- Jangan buat severity (low/medium/high) sebagai class/label yang dipelajari model.
- Jangan lakukan random split per-gambar untuk train/val/test — wajib split berbasis segmen/ruas geografis.
- Jangan hardcode preprocessing parameter yang berbeda antara training dan rencana inference — harus ada satu sumber kebenaran (config file) yang dipakai kedua sisi.
- Jangan jadikan INT8 sebagai precision default untuk model produksi tanpa validasi eksplisit terhadap degradasi missed-detection.
- Jangan mulai training penuh sebelum skrip validasi dataset dan skrip splitting-leakage-check berhasil dijalankan tanpa warning.
- Jangan laporkan hanya metrik agregat sebagai bukti model siap produksi — wajib sertakan breakdown stratified per kondisi (siang/malam/hujan/kering).
- Jangan jalankan `export_model.py` sebelum model kandidat lolos `regression_gate.py` terhadap baseline produksi saat ini.
- Jangan hardcode path absolut atau asumsi environment (mis. path Google Drive khusus Colab, atau path disk lokal khusus server) langsung di kode — semua harus lewat environment profile yang configurable.
- Jangan buat training loop yang tidak bisa resume dari checkpoint — session Colab bisa terputus kapan saja, dan training berjam-jam yang hilang total karena ini adalah kegagalan desain, bukan nasib buruk.

## Deliverable Akhir yang Diharapkan

Kode lengkap sesuai struktur di atas, dapat dijalankan end-to-end dari data mentah (gambar + anotasi) → validasi → HPO → training (pretrain+finetune) → evaluasi (agregat, severity, stratified, error analysis) → regression gate → export TensorRT FP16 siap deploy, beserta dokumentasi ablation study, model card, dan versi dataset yang tercatat lewat DVC.
