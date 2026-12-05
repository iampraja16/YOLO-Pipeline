---
name: "YOLO Pipeline — Konsol Operasional"
description: "Sistem desain konsol operasional minimalis untuk tim computer vision on-prem dengan permukaan terang hangat, sidebar hijau gelap, dan aksen teal."
---

## Overview

**YOLO Pipeline** adalah aplikasi internal tim computer vision untuk menyiapkan dataset beranotasi, menguji augmentasi gambar, menjalankan training YOLO di worker Linux on-prem, memantau log run, dan menggunakan checkpoint untuk pra-anotasi CVAT.

Gaya visual mengusung **konsol operasional minimalis**: permukaan kanvas terang yang hangat, panel putih bersih dengan batas tipis, sidebar navigasi dan area log hijau gelap berkarakter teknis, serta aksen teal yang tenang untuk satu aksi utama per langkah. Tidak ada gradien dekoratif, efek kaca, atau bayangan berat; kedalaman dibentuk oleh perbedaan bidang permukaan, garis pemisah tipis, dan hierarki tipografi yang tegas.

## Colors

Palet memisahkan permukaan kerja terang yang nyaman dibaca dalam waktu lama dari area navigasi dan log teknis yang gelap. Semua pasangan warna teks dan latar memenuhi rasio kontras minimal 4,5:1, dan status operasional selalu dipasangkan dengan ikon serta label teks.

- **Token dasar → fungsi semantik → komponen:**
  - `#F5F5F0` → `surface` → Latar kanvas utama aplikasi
  - `#FFFFFF` → `surface-panel` → Kartu, tabel, formulir, dan panel inspeksi
  - `#DBE2DC` → `outline` → Garis pemisah panel, tabel, dan bingkai kontrol
  - `#102923` → `sidebar` / `terminal` → Latar sidebar navigasi desktop dan area log worker
  - `#13664E` → `primary` → Tombol aksi utama, cincin fokus, dan tautan aktif
  - `#162E29` → `on-surface` → Teks utama, judul, dan nilai tabel
  - `#536660` → `on-surface-muted` → Label sekunder, metadata waktu, dan teks bantuan

```yaml
colors:
  primary: "#13664E"
  primary-hover: "#0F523F"
  on-primary: "#FFFFFF"
  primary-tint: "#E6F2EE"
  on-primary-tint: "#13664E"
  surface: "#F5F5F0"
  on-surface: "#162E29"
  on-surface-muted: "#536660"
  surface-panel: "#FFFFFF"
  on-surface-panel: "#162E29"
  surface-subtle: "#EEF2EE"
  on-surface-subtle: "#162E29"
  outline: "#DBE2DC"
  outline-strong: "#B8C4BC"
  sidebar: "#102923"
  on-sidebar: "#F5F5F0"
  on-sidebar-muted: "#9FB3AC"
  sidebar-active: "#1B4037"
  on-sidebar-active: "#FFFFFF"
  viewport: "#161B1A"
  on-viewport: "#F5F5F0"
  success-container: "#EAF7ED"
  on-success-container: "#166534"
  warning-container: "#FFF4DF"
  on-warning-container: "#92400E"
  error-container: "#FFF0EF"
  on-error-container: "#B91C1C"
  neutral-container: "#E9ECE9"
  on-neutral-container: "#3B4B46"
  annotation-plate: "#22C55E"
  annotation-secondary: "#F59E0B"
```

## Typography

Sistem menggunakan **Inter** untuk seluruh antarmuka dan **JetBrains Mono** untuk ID run, seed, jalur file, parameter teknis, dan keluaran log worker. Angka pada tabel, metrik epoch, dan stempel waktu menggunakan `tabular-nums` agar kolom sejajar saat dipindai.

```yaml
typography:
  headline-lg:
    fontFamily: "Inter"
    fontSize: 28px
    fontWeight: 600
    lineHeight: 36px
    letterSpacing: -0.5px
  headline-lg-mobile:
    fontFamily: "Inter"
    fontSize: 24px
    fontWeight: 600
    lineHeight: 32px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Inter"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.25px
  title-md:
    fontFamily: "Inter"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  body-md:
    fontFamily: "Inter"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0px
  label-sm:
    fontFamily: "Inter"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.1px
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  mono-xs:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0px
```

## Layout & Spacing

Menggunakan grid berbasis skala **4 / 8 / 12 / 16 / 24 / 32 px**. Pada desktop **1440 px**, shell terdiri dari sidebar tetap selebar `232px` di sisi kiri dan area konten utama fleksibel dengan padding `24px` hingga `32px`. Panel resep pada Studio augmentasi berukuran sekitar `320px`–`340px`. Pada viewport sempit **375 px**, navigasi berpindah ke bilah atas dengan tautan yang membungkus rapi, dan panel multi-kolom tersusun vertikal.

```yaml
spacing:
  space-1: 4px
  space-2: 8px
  space-3: 12px
  space-4: 16px
  space-6: 24px
  space-8: 32px
```

## Elevation & Depth

Permukaan datar berlapis menggunakan garis pemisah tipis `1px solid #DBE2DC` alih-alih bayangan berat. Kontras bidang antara kanvas `#F5F5F0` dan panel `#FFFFFF` sudah memisahkan area kerja secara jelas. Bayangan halus (`0 4px 16px rgba(16, 41, 35, 0.08)`) hanya digunakan untuk dialog konfirmasi atau popover mengambang.

## Shapes

Sudut membulat menjaga kesan teknis yang rapi dan konsisten: `8px` untuk kontrol input, tombol, dan kartu internal; `12px` untuk panel utama dan dialog; `9999px` untuk lencana status pill.

```yaml
rounded:
  sm: 4px
  DEFAULT: 8px
  md: 10px
  lg: 12px
  full: 9999px
```

## Motion & Micro-interaction

Gerakan bersifat fungsional, cepat, dan menghormati `prefers-reduced-motion`. Perubahan status hover/fokus berlangsung dalam `120ms`, sedangkan transisi panel atau dialog berlangsung `200ms`. Tidak ada animasi dekoratif yang berulang tanpa makna operasional.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 200ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

- **Bahasa:** Bahasa Indonesia yang ringkas, lugas, dan operasional. Pertahankan istilah teknis yang sudah dikenal operator: `dataset`, `run`, `checkpoint`, `fine-tune`, `pretrain`, `Detect`, `preset`, `seed`, `epoch`.
- **Kapitalisasi:** Sentence case pada judul halaman, tombol aksi, dan label formulir.
- **Label aksi:** Gunakan kata kerja spesifik (*Jalankan job*, *Terbitkan dataset*, *Stop setelah checkpoint*, *Unduh paket CVAT*, *Coba efek*, *Coba resep*).
- **Format angka & ID:** ID run menggunakan format `proyek/stage/run_NNN` atau `proyek/run_NNN` (legacy) dengan font monospace. Gunakan koma untuk desimal pada angka antarmuka Indonesia bila sesuai konteks (`0,25`) atau titik pada parameter teknis (`best.pt`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Banner** → `@components/banner.html` — `banner-info`, `banner-with-action`, `banner-dismissible`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
