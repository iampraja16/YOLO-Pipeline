"""
inference_demo.py — Demo inferensi pothole detection di laptop/lokal.

Fitur:
- Frame skipping: hanya proses setiap N frame, sisanya pakai hasil terakhir
- Resize input untuk kecepatan (bisa turunkan dari 640)
- Tampilkan FPS real-time
- Bisa input: webcam, file video, atau folder gambar

Cara pakai:
    # Webcam
    python inference_demo.py --source 0 --model best.pt

    # File video
    python inference_demo.py --source video.mp4 --model best.pt

    # Folder gambar
    python inference_demo.py --source /path/to/images/ --model best.pt

    # Tanpa tampilan (headless/server), simpan output video
    python inference_demo.py --source video.mp4 --model best.pt --no-show --save

Tips untuk FPS tinggi di laptop:
    --skip 3        # proses 1 dari setiap 3 frame
    --imgsz 320     # input lebih kecil, lebih cepat (kurang akurat)
    --conf 0.3      # confidence threshold
    --device cpu    # paksa CPU kalau GPU laptop lemah
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Pothole detection inference demo")
    parser.add_argument("--source", default="0", help="Input: webcam index, video path, atau folder gambar")
    parser.add_argument("--model", default="best.pt", help="Path ke model (.pt atau .onnx)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input model (320/640)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--skip", type=int, default=2, help="Proses 1 dari setiap N frame (1=semua frame)")
    parser.add_argument("--device", default=None, help="'cpu', '0', dll. Auto-detect jika tidak diset")
    parser.add_argument("--no-show", action="store_true", help="Tidak tampilkan window (untuk headless)")
    parser.add_argument("--save", action="store_true", help="Simpan output video ke output.mp4")
    return parser.parse_args()


def draw_results(frame, results, fps: float, frame_count: int, skip: int, is_cached: bool):
    """Gambar mask, bbox, dan info di atas frame."""
    annotated = frame.copy()

    if results is not None and results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy()
        boxes = results[0].boxes

        for i, mask in enumerate(masks):
            # Resize mask ke ukuran frame
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            mask_bool = mask_resized > 0.5

            # Overlay mask hijau semi-transparan
            overlay = annotated.copy()
            overlay[mask_bool] = [0, 200, 0]
            annotated = cv2.addWeighted(annotated, 0.6, overlay, 0.4, 0)

            # Gambar kontur
            contours, _ = cv2.findContours(
                mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(annotated, contours, -1, (0, 255, 0), 2)

            # Label confidence
            if boxes is not None and i < len(boxes):
                conf = float(boxes.conf[i])
                x1, y1, x2, y2 = map(int, boxes.xyxy[i])
                label = f"pothole {conf:.2f}"
                cv2.putText(annotated, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Info overlay
    info_lines = [
        f"FPS: {fps:.1f}",
        f"Frame: {frame_count}",
        f"Skip: 1/{skip}",
        f"{'[CACHED]' if is_cached else '[LIVE]  '}",
    ]
    for i, line in enumerate(info_lines):
        color = (0, 165, 255) if is_cached else (255, 255, 255)
        cv2.putText(annotated, line, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)   # shadow
        cv2.putText(annotated, line, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return annotated


def main():
    args = parse_args()

    # Import ultralytics di sini supaya error import tidak crash di awal
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics tidak terinstall. Jalankan: pip install ultralytics")
        return

    # Load model
    print(f"Loading model: {args.model}")
    device = args.device
    if device is None:
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    print(f"Device: {device}")

    model = YOLO(args.model, task="segment")

    # Buka source
    source = args.source
    if source.isdigit():
        source = int(source)

    # Cek apakah folder gambar
    is_image_folder = isinstance(source, str) and Path(source).is_dir()

    if is_image_folder:
        image_files = (
            sorted(Path(source).glob("*.jpg")) +
            sorted(Path(source).glob("*.jpeg")) +
            sorted(Path(source).glob("*.png")) +
            sorted(Path(source).glob("*.JPG")) +
            sorted(Path(source).glob("*.JPEG")) +
            sorted(Path(source).glob("*.PNG"))
        )
        print(f"Mode: folder gambar ({len(image_files)} file)")
        _run_on_images(model, image_files, args, device)
        return

    # Mode video / webcam
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Tidak bisa membuka source: {source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_source = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Source: {w}x{h} @ {fps_source:.0f}fps")

    # Writer untuk save output
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, fps_source, (w, h))
        print("Output akan disimpan ke output.mp4")

    # Loop utama
    frame_count = 0
    last_results = None
    fps_display = 0.0
    t_prev = time.time()
    fps_buffer = []

    print(f"Frame skip: 1/{args.skip} — tekan 'q' untuk berhenti")
    print(f"Imgsz: {args.imgsz}, Conf: {args.conf}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        is_cached = True

        # Proses hanya setiap args.skip frame
        if frame_count % args.skip == 0:
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=device,
                verbose=False,
            )
            last_results = results
            is_cached = False

        # Hitung FPS
        t_now = time.time()
        fps_buffer.append(1.0 / max(t_now - t_prev, 1e-6))
        if len(fps_buffer) > 30:
            fps_buffer.pop(0)
        fps_display = sum(fps_buffer) / len(fps_buffer)
        t_prev = t_now

        # Gambar hasil
        annotated = draw_results(frame, last_results, fps_display, frame_count, args.skip, is_cached)

        if writer:
            writer.write(annotated)

        if not args.no_show:
            cv2.imshow("Pothole Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("+"):
                args.skip = max(1, args.skip - 1)
                print(f"Skip: 1/{args.skip}")
            elif key == ord("-"):
                args.skip += 1
                print(f"Skip: 1/{args.skip}")
        else:
            # Headless: print progress setiap 30 frame
            if frame_count % 30 == 0:
                print(f"Frame {frame_count} | FPS: {fps_display:.1f} | Skip: 1/{args.skip}")

    cap.release()
    if writer:
        writer.release()
        print("Video disimpan ke output.mp4")
    if not args.no_show:
        cv2.destroyAllWindows()

    print(f"Selesai. Total frame: {frame_count}")


def _run_on_images(model, image_files, args, device):
    """Inferensi pada folder gambar, simpan hasil ke output_images/."""
    from ultralytics import YOLO
    out_dir = Path("output_images")
    out_dir.mkdir(exist_ok=True)

    times = []
    for i, img_path in enumerate(image_files):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        t0 = time.time()
        results = model.predict(
            frame, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False
        )
        times.append(time.time() - t0)

        annotated = draw_results(frame, results, 1.0 / times[-1], i + 1, 1, False)
        cv2.imwrite(str(out_dir / img_path.name), annotated)

        if (i + 1) % 10 == 0:
            avg_ms = sum(times[-10:]) / 10 * 1000
            print(f"[{i+1}/{len(image_files)}] avg inference: {avg_ms:.1f}ms ({1000/avg_ms:.1f} FPS)")

    print(f"Hasil disimpan ke {out_dir}/")
    if times:
        avg = sum(times) / len(times) * 1000
        print(f"Rata-rata inference: {avg:.1f}ms ({1000/avg:.1f} FPS)")


if __name__ == "__main__":
    main()
