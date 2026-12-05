# PROMPT — Inference Pipeline (NVIDIA DeepStream): Real-Time Pothole Detection di Jetson Orin NX + ZED X

## Role

Anda adalah embedded systems engineer / edge AI engineer senior yang berspesialisasi di NVIDIA DeepStream SDK dan real-time computer vision pada Jetson platform. Bangun inference pipeline production-grade berbasis **DeepStream** (bukan custom Python capture-loop) untuk berjalan kontinu di kendaraan bergerak.

## Konteks & Kenapa DeepStream

Sistem mendeteksi lubang jalan tol dari kendaraan bergerak (60-100 km/jam), 2-3 unit kamera **ZED X** (Stereolabs, GMSL2) untuk cakupan 3-4 lajur, diproses di **NVIDIA Jetson Orin NX**, real-time tanpa dependency cloud. DeepStream dipilih karena menyediakan hardware-accelerated video pipeline (NVDEC, VIC), batching multi-stream native (`nvstreammux`), dan tracker terintegrasi — lebih efisien daripada membangun threading/queue manual untuk 2-3 kamera paralel.

**Model segmentasi**: 1 class "pothole" (severity dihitung terpisah secara deterministik, BUKAN class ML — lihat Prinsip Desain).

---

## ⚠️ WAJIB DILAKUKAN DI AWAL: FASE RISET

Sebelum menulis satu baris kode pipeline, **riset aktif wajib** dilakukan (web search / baca dokumentasi resmi terbaru). Jangan andalkan pengetahuan yang mungkin usang — DeepStream, ZED SDK, dan pola integrasi community model berubah cukup sering.

### A. Riset kompatibilitas versi (paling kritis, blocking semua yang lain)

1. Cari versi **JetPack** yang terpasang/akan dipasang di Jetson Orin NX target, lalu cocokkan dengan versi **DeepStream SDK** yang kompatibel (DeepStream punya requirement JetPack yang ketat per versi — jangan asumsikan versi terbaru selalu kompatibel).
2. Cocokkan versi **ZED SDK** yang mendukung ZED X dengan versi JetPack yang sama — pastikan ketiganya (JetPack, DeepStream, ZED SDK) punya irisan versi yang kompatibel, karena ini kombinasi tiga dependency yang masing-masing punya requirement ketat sendiri-sendiri.
3. Dokumentasikan kombinasi versi final yang dipilih dan alasannya di `docs/version_compatibility_matrix.md` sebelum lanjut instalasi apapun.

### B. Riset integrasi ZED X ↔ DeepStream (sudah ada jalur resmi, jangan reinvent)

4. Pelajari repo resmi **`stereolabs/zed-gstreamer`** (github.com/stereolabs/zed-gstreamer) — paket ini menyediakan element `zedsrc` (capture RGB+depth dari ZED X dengan dukungan zero-copy NV12 di Jetson untuk kamera GMSL), `zeddemux` (memisahkan stream jadi `src_left` dan `src_aux`/depth), dan `zedmeta` (metadata positional tracking & sensor). Paket ini **sudah menyediakan skrip pipeline teroptimasi untuk integrasi DeepStream secara resmi** — pelajari skrip contoh di folder `scripts/jetson` sebelum membangun pipeline dari nol.
5. Verifikasi versi minimum ZED SDK yang dibutuhkan untuk fitur zero-copy NV12 pada ZED X (dokumentasi menyebut SDK 5.2+ sebagai syarat — konfirmasi ulang versi terbaru).
6. Cari cara mengakses **depth map** dan **intrinsic parameter kamera** dari `zedmeta` / element ZED lain agar bisa dipakai modul severity calculation downstream — pastikan depth data tetap tersinkron dengan frame RGB yang sama saat melewati `zeddemux`.
7. Cari cara mengunci **exposure manual** (bukan auto-exposure) via property `zedsrc` atau API ZED SDK terkait, dan cara sinkronisasi timestamp hardware antar-kamera untuk 2-3 unit ZED X yang berjalan paralel.
8. Cari cara membaca data **GNSS/IMU** — apakah ZED X punya sensor internal yang relevan, atau tetap butuh modul GNSS eksternal terpisah yang di-sync manual ke timestamp frame.

### C. Riset integrasi model YOLO-seg ↔ DeepStream

9. Pelajari repo **`marcoslucianops/DeepStream-Yolo`** (github.com/marcoslucianops/DeepStream-Yolo), khususnya `docs/YOLO26.md` dan file `utils/export_yolo26.py` — ini pola referensi untuk export ONNX dan decoding box YOLO26 yang **NMS-free** (tidak butuh NMS tambahan, pakai `cluster-mode=4`, resize center-padding via `maintain-aspect-ratio=1` + `symmetric-padding=1`).
10. Pelajari repo **`marcoslucianops/DeepStream-Yolo-Seg`** (github.com/marcoslucianops/DeepStream-Yolo-Seg), khususnya `docs/YOLO11_Seg.md` dan `utils/export_yolo11_seg.py` — ini pola referensi untuk export ONNX model segmentasi (NMS di-bake ke graph ONNX via parameter conf-threshold/iou-threshold/max-detections) dan parser `NvDsInferParseYoloSeg` yang mendekode box + mask coefficient + prototype mask.
11. **Verifikasi ulang status terkini**: cek apakah community sudah menambahkan dukungan YOLO26-Seg resmi di salah satu repo di atas sejak riset ini ditulis — proyek ini aktif dikembangkan, kondisi bisa berubah. Jangan asumsikan gap ini permanen tanpa mengecek ulang.

**Dokumentasikan seluruh temuan fase riset** di `docs/research_findings.md` sebelum melanjutkan ke implementasi, termasuk asumsi yang terpaksa dibuat karena dokumentasi tidak lengkap.

---

## ⚠️ Known Gap: YOLO26-Seg Belum Didukung Native — Decision Framework Wajib Diikuti

Berdasarkan analisis: **DeepStream-Yolo** mendukung YOLO26 untuk deteksi (NMS-free, well documented). **DeepStream-Yolo-Seg** baru mendukung sampai YOLO11-Seg/YOLOv8-Seg/RF-DETR-Seg — **belum ada YOLO26-Seg** karena YOLO26 (NMS-free) dan model -Seg lain (NMS di-bake ke ONNX untuk align dengan mask index) memakai dua paradigma output yang berbeda. Menggabungkan keduanya butuh custom engineering, bukan sekadar ganti config.

**Jangan langsung lompat ke menulis parser CUDA custom.** Ikuti urutan tier berikut, dan pindah ke tier berikutnya HANYA jika tier sebelumnya terbukti tidak layak (dokumentasikan alasan pindah tier):

### Tier 1 (WAJIB DICOBA PERTAMA): Raw tensor output + decoding Python

- Konfigurasikan `gst-nvinfer` dengan `output-tensor-meta=1` di config_infer, supaya DeepStream **tidak** menjalankan parser bawaan/custom C++ — cukup mengeluarkan raw output tensor dari TensorRT engine sebagai metadata.
- Tulis **probe function Python** (via `pyds`) yang mengambil raw tensor tersebut dan melakukan decoding box (NMS-free, ikuti logic dari `export_yolo26.py`/dokumentasi YOLO26) + decoding mask (prototype × coefficient, ikuti logic dari `export_yolo11_seg.py`/`NvDsInferParseYoloSeg`) — **mirror logic Python asli dari source code Ultralytics untuk task segmentasi**, bukan menerka-nerka format output.
- Keuntungan: jauh lebih mudah didebug dan divalidasi secara numerik dibanding CUDA/C++, karena bisa dites langsung dengan numpy/torch dan dibandingkan terhadap output PyTorch asli.
- **Validasi wajib**: bandingkan hasil decoding Python ini terhadap output inferensi PyTorch langsung (non-DeepStream) pada sample yang sama — harus match dalam toleransi yang wajar sebelum dianggap tier ini berhasil.
- **Ukur FPS aktual** dengan pendekatan ini — decoding di Python (bahkan lewat probe function) punya overhead lebih tinggi dari native C++ parser. Jika FPS tidak memenuhi kebutuhan real-time (lihat target FPS di bagian Reliability & Monitoring), baru pindah ke Tier 2.

### Tier 2 (jika Tier 1 tidak cukup cepat): Custom C++/CUDA parser

- Tulis custom parser (analog `NvDsInferParseYoloSeg` tapi untuk YOLO26-Seg) yang mengombinasikan: box decoding NMS-free (referensi pola `NvDsInferParseYolo` dari DeepStream-Yolo) + mask decoding prototype/coefficient (referensi pola `NvDsInferParseYoloSeg` dari DeepStream-Yolo-Seg).
- Tulis exporter ONNX custom (`export_yolo26_seg.py`) yang menghasilkan output tensor dengan layout yang bisa didekode parser di atas.
- **Ini R&D berisiko tinggi** — beri buffer waktu ekstra, dan wajib ada validasi numerik ketat (bandingkan setiap tahap: raw box output, hasil setelah cluster/NMS, mask akhir) terhadap output PyTorch asli sebelum dipercaya untuk produksi.
- Set `cluster-mode=4` (mengikuti pola YOLO26 non-seg) karena sifatnya tetap NMS-free.

### Tier 3 (safety net jadwal — TIDAK memalukan untuk dipakai): Fallback ke YOLO11-Seg

- Jika Tier 1 dan Tier 2 sama-sama tidak selesai dalam budget waktu yang wajar, **gunakan YOLO11-Seg** sebagai model produksi. Repo `DeepStream-Yolo-Seg` sudah mendukungnya secara native dan battle-tested (`export_yolo11_seg.py`, parser `NvDsInferParseYoloSeg`, config `config_infer_primary_yolo11_seg.txt`).
- Ini konsisten dengan pipeline training di Prompt 1 yang memang sudah dirancang untuk ablation lintas-arsitektur — YOLO11-seg adalah salah satu kandidat yang sudah dipertimbangkan sejak awal, bukan kompromi darurat yang tidak terduga.
- **Keputusan pindah ke Tier 3 harus didokumentasikan** (alasan, waktu yang sudah dihabiskan di Tier 1/2, rencana revisit di masa depan jika community sudah menambahkan dukungan YOLO26-Seg).

---

## Prinsip Desain yang WAJIB Dipegang (tidak berubah dari versi sebelumnya)

1. **Severity classification adalah kalkulasi deterministik, bukan output model.** Model hanya menghasilkan segmentation mask "pothole". Modul terpisah menghitung diameter fisik dari mask + depth map, lalu klasifikasi ke low/medium/high berdasarkan threshold **configurable** (default <75cm, 75-100cm, >100cm).
2. **Preprocessing di inference harus identik dengan training** — rujuk `preprocessing_config.yaml` dari pipeline training (Prompt 1).
3. **Precision: FP16** (`network-mode=2` di config_infer), bukan INT8, sesuai keputusan training pipeline.
4. Sistem harus bisa berjalan **unattended** dalam jangka panjang tanpa intervensi manual untuk error minor.

## 1. Arsitektur Pipeline DeepStream

```
[ZED X #1] ─┐
[ZED X #2] ─┼─ zedsrc → zeddemux (split RGB/depth) ─┐
[ZED X #3] ─┘                                        │
                                                       ▼
                                          nvstreammux (batch multi-kamera)
                                                       │
                                                       ▼
                                    gst-nvinfer (model segmentasi, FP16, Tier 1/2/3)
                                                       │
                                                       ▼
                                   [opsional] nvtracker (evaluasi vs ByteTrack custom)
                                                       │
                                                       ▼
                              probe function custom (Python/pyds):
                              - severity calculation (deterministik)
                              - dedup spasial GPS lintas-pass
                              - evidence packaging
                                                       │
                                                       ▼
                                    penyimpanan lokal (SQLite + file) → sync server pusat
```

- **`nvstreammux`**: batch 2-3 stream kamera jadi satu batch inferensi — manfaatkan ini untuk efisiensi dibanding inferensi per-kamera terpisah.
- **`nvtracker`**: evaluasi apakah tracker bawaan DeepStream (NvDCF/IOU) cukup untuk menjaga ID persisten lubang antar-frame, dibanding implementasi ByteTrack custom. Jika `nvtracker` memberi stabilitas ID yang cukup, prioritaskan itu karena sudah terintegrasi native dengan metadata DeepStream (`NvDsObjectMeta`) dan berjalan di GPU — lebih ringan daripada tracker custom Python. Dokumentasikan hasil evaluasi ini.
- **Probe function**: severity calculation, deduplikasi GPS lintas-pass, dan evidence packaging tetap logic custom Python (karena ini bukan tugas computer vision generik yang DeepStream sediakan built-in) — di-attach sebagai buffer probe pada pad setelah tracker.

## 2. Modul Capture (ZED X via zed-gstreamer)

- Gunakan `zedsrc` untuk tiap unit kamera, dengan exposure terkunci manual dan resolusi target (1080p/2K).
- Gunakan `zeddemux` untuk memisahkan RGB (`src_left`) dan depth (`src_aux`), pastikan keduanya tetap bisa dikorelasikan ke frame yang sama (frame_id/timestamp) di tahap downstream.
- Sinkronkan timestamp hardware tiap kamera dengan reading GNSS terdekat (interpolasi/nearest-match jika rate berbeda).
- Implementasikan reconnect logic di level pipeline (GStreamer bus error handling) jika salah satu `zedsrc` terputus — jangan biarkan seluruh pipeline mati karena satu kamera bermasalah.

## 3. Modul Severity Calculation (deterministik, tidak berubah prinsipnya)

- Reference ground-plane depth: median depth area non-lubang di sekitar deteksi pada frame yang sama (bukan nilai statis, karena tinggi kamera berubah akibat suspensi).
- Depth relatif lubang = reference − depth terukur pada area mask.
- Konversi kontur mask (piksel) → satuan fisik (cm) memakai intrinsic parameter kamera (dari ZED SDK/`zedmeta`).
- Klasifikasi ke severity class berdasarkan threshold configurable.
- **Tulis sebagai fungsi pure/testable** (input: mask array, depth array, intrinsics → output: diameter, depth, severity_class) yang tidak bergantung pada DeepStream/GStreamer runtime — supaya bisa di-unit-test dengan data sintetis tanpa perlu menjalankan pipeline penuh.

## 4. Modul Tracking & Deduplikasi

- Evaluasi `nvtracker` (Tier pertama, lebih ringan) vs ByteTrack custom (jika `nvtracker` tidak memberi stabilitas ID yang cukup untuk use case ini) untuk tracking dalam satu lintasan.
- Deduplikasi lintas-pass tetap custom: klaster spasial berbasis GPS (radius configurable) untuk mencegah pelaporan berulang pada kunjungan berikutnya, dengan opsi mode "laporan baru" vs "update status lubang existing" (configurable).

## 5. Modul Evidence Packaging & Storage

- Simpan tiap deteksi final (setelah tracking/dedup) ke database lokal (SQLite): crop RGB, crop/snapshot depth, koordinat GPS, timestamp, severity class, diameter, confidence, ID kamera, **versi model dan tier yang dipakai (1/2/3)** untuk audit trail.
- Modul sinkronisasi berkala ke server pusat dengan retry logic dan penandaan record yang sudah tersinkron.

## 6. Reliability & Monitoring

- **Watchdog/process supervisor** untuk restart pipeline DeepStream (bukan hanya sub-modul Python) jika GStreamer pipeline masuk state ERROR atau hang.
- **Fail-safe recording**: jalur rekam raw stream (via `zedsrc` + encoder terpisah) sebagai fallback jika pipeline inferensi utama gagal.
- **Logging performa**: FPS aktual per kamera, **P99 latency** end-to-end (dari capture sampai evidence tersimpan), suhu SoC berkala.
- **Thermal & clock stability**: pin clock (`jetson_clocks`) saat startup.
- **Soak-test mode**: mode operasi durasi panjang khusus untuk validasi stabilitas FPS/latency, menghasilkan laporan ringkasan.
- Tentukan **target FPS minimum eksplisit** (turunkan dari kecepatan 100 km/jam dan overlap frame yang diinginkan) sebagai acuan lolos/tidaknya Tier 1 di bagian Decision Framework.

## 7. Configuration Management

Semua berikut harus config-driven (YAML/JSON atau config_infer DeepStream), bukan hardcoded:
- Path model TensorRT engine, ONNX, dan preprocessing config.
- Parameter kamera (resolusi, exposure, jumlah unit dan posisi lajur).
- Tier aktif yang dipakai (1/2/3) — harus terlihat jelas di config, bukan tersembunyi di kode.
- Threshold severity classification (cm).
- Parameter tracking (confidence threshold, radius dedup GPS).
- Path storage lokal dan konfigurasi sinkronisasi server pusat.

## 8. Testing Strategy

- **Unit test modul severity calculation** dengan data sintetis, tanpa dependency DeepStream/hardware.
- **Validasi numerik Tier 1/2**: skrip yang membandingkan output decoding custom (Python probe atau CUDA parser) terhadap output inferensi PyTorch/Ultralytics native pada sample test set yang sama — wajib lolos toleransi error yang terdefinisi sebelum tier tersebut dianggap valid untuk produksi.
- **Integration test offline**: manfaatkan kapabilitas recording ZED SDK (SVO) atau GStreamer filesink untuk merekam sesi nyata, dijadikan input pipeline untuk testing berulang tanpa kamera fisik menyala tiap kali.
- Test logic deduplikasi (pastikan lubang yang sama tidak terhitung dua kali pada simulasi lintasan berulang).

## 9. Struktur Folder yang Diharapkan

```
pothole-inference-deepstream/
├── configs/
│   ├── config_infer_primary_pothole_seg.txt
│   ├── deepstream_app_config.txt
│   ├── camera_config.yaml
│   ├── severity_thresholds.yaml
│   └── system_config.yaml
├── docs/
│   ├── version_compatibility_matrix.md   ← wajib ada sebelum instalasi
│   └── research_findings.md               ← wajib ada sebelum implementasi
├── src/
│   ├── capture/              ← wrapper zedsrc/zeddemux config
│   ├── tier1_python_decode/  ← probe function decoding (jika Tier 1 dipakai)
│   ├── tier2_custom_parser/  ← C++/CUDA parser (jika Tier 2 dipakai)
│   ├── severity/
│   ├── tracking/
│   ├── storage/
│   └── monitoring/
├── scripts/
│   ├── run_pipeline.py
│   ├── run_soak_test.py
│   ├── validate_tier_output_numerically.py
│   └── replay_recorded_session.py
├── tests/
├── requirements.txt
└── README.md
```

## Yang TIDAK Boleh Dilakukan

- Jangan langsung menulis custom CUDA parser (Tier 2) tanpa mencoba dan mengevaluasi Tier 1 terlebih dahulu.
- Jangan menganggap gap YOLO26-Seg sudah pasti permanen tanpa mengecek ulang status terkini kedua repo di fase riset.
- Jangan membangun capture ZED X dari nol tanpa mempelajari `zed-gstreamer` resmi terlebih dahulu.
- Jangan gunakan auto-exposure untuk capture di kondisi kecepatan tinggi.
- Jangan percaya hasil decoding Tier 1/Tier 2 tanpa validasi numerik eksplisit terhadap output PyTorch/Ultralytics native.
- Jangan buat severity calculation bergantung pada model/inferensi kedua — tetap modul deterministik terpisah.
- Jangan hardcode threshold severity atau tier yang dipakai di dalam kode.
- Jangan lewati dokumentasi `version_compatibility_matrix.md` dan `research_findings.md` — dua file ini bukti verifikasi, bukan formalitas.

## Deliverable Akhir yang Diharapkan

Pipeline DeepStream lengkap sesuai struktur di atas, berjalan di Jetson Orin NX dengan 2-3 unit ZED X, menghasilkan record deteksi lubang dengan severity terklasifikasi tersimpan lokal — dilengkapi dokumentasi hasil riset kompatibilitas versi, hasil evaluasi tier YOLO26-Seg (atau keputusan fallback ke YOLO11-Seg beserta alasannya), dan laporan soak-test stabilitas FPS.
