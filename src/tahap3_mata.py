# tahap3_mata.py
# Tahap 3: Mengambil 6 titik landmark tiap mata dari MediaPipe Face Landmarker
#          (penerus Face Mesh) dan menggambarnya di layar untuk verifikasi visual.

import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

# Indeks 6 landmark tiap mata dengan urutan [p1, p2, p3, p4, p5, p6]:
# p1 & p4 = sudut horizontal mata; (p2, p6) & (p3, p5) = pasangan vertikal kelopak atas-bawah
INDEKS_MATA_KANAN = [33, 160, 158, 133, 153, 144]
INDEKS_MATA_KIRI = [362, 385, 387, 263, 373, 380]


def buka_webcam():
    """Mencoba membuka webcam dengan beberapa backend OpenCV di Windows."""
    daftar_coba = [
        (0, cv2.CAP_DSHOW, "CAP_DSHOW (indeks 0)"),
        (0, cv2.CAP_MSMF, "CAP_MSMF (indeks 0)"),
        (1, cv2.CAP_DSHOW, "CAP_DSHOW (indeks 1)"),
    ]
    for indeks, backend, nama in daftar_coba:
        cap = cv2.VideoCapture(indeks, backend)
        if cap.isOpened():
            berhasil, _ = cap.read()
            if berhasil:
                print(f"[OK] Webcam terbuka menggunakan {nama}")
                return cap
        cap.release()
    return None


def buat_landmarker():
    """Inisialisasi MediaPipe Face Landmarker (penerus Face Mesh) dalam mode VIDEO."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"File model tidak ditemukan di: {MODEL_PATH}")

    opsi = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
    )
    return vision.FaceLandmarker.create_from_options(opsi)


def ambil_koordinat_mata(landmarks, daftar_indeks, lebar, tinggi):
    """Mengubah landmark ternormalisasi (0..1) menjadi koordinat piksel (x, y)."""
    titik_mata = []
    for idx in daftar_indeks:
        lm = landmarks[idx]
        x = int(lm.x * lebar)
        y = int(lm.y * tinggi)
        titik_mata.append((x, y))
    return titik_mata


def gambar_mata(frame, titik_mata, warna_kontur=(0, 255, 0)):
    """Menggambar kontur mata, garis ukur EAR (horizontal & vertikal), dan 6 titiknya."""
    # Kontur segi enam mata
    kontur = np.array(titik_mata, dtype=np.int32)
    cv2.polylines(frame, [kontur], isClosed=True, color=warna_kontur, thickness=1)

    # Garis horizontal p1-p4 (biru muda)
    cv2.line(frame, titik_mata[0], titik_mata[3], (255, 255, 0), 1)
    # Dua garis vertikal p2-p6 dan p3-p5 (merah)
    cv2.line(frame, titik_mata[1], titik_mata[5], (0, 0, 255), 1)
    cv2.line(frame, titik_mata[2], titik_mata[4], (0, 0, 255), 1)

    # Gambar 6 titik landmark (kuning untuk sudut p1/p4, hijau untuk kelopak p2/p3/p5/p6)
    for i, (x, y) in enumerate(titik_mata):
        warna_titik = (0, 255, 255) if i in (0, 3) else (0, 255, 0)
        cv2.circle(frame, (x, y), 3, warna_titik, -1)


def main():
    try:
        landmarker = buat_landmarker()
        print("[OK] MediaPipe Face Landmarker berhasil dimuat.")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model: {e}")
        return

    cap = buka_webcam()
    if cap is None:
        print("[ERROR] Webcam tidak bisa dibuka.")
        landmarker.close()
        return

    print("[INFO] Dekatkan wajah secukupnya untuk memastikan 6 titik pas di kedua mata.")
    print("[INFO] Tekan tombol 'q' pada jendela video untuk keluar.")
    waktu_mulai = time.perf_counter()
    timestamp_sebelumnya = -1

    while True:
        berhasil, frame = cap.read()
        if not berhasil:
            print("[ERROR] Gagal membaca frame dari webcam.")
            break

        frame = cv2.flip(frame, 1)
        tinggi, lebar, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int((time.perf_counter() - waktu_mulai) * 1000)
        if timestamp_ms <= timestamp_sebelumnya:
            timestamp_ms = timestamp_sebelumnya + 1
        timestamp_sebelumnya = timestamp_ms

        hasil = landmarker.detect_for_video(mp_image, timestamp_ms)

        if hasil.face_landmarks:
            landmarks = hasil.face_landmarks[0]

            mata_kanan = ambil_koordinat_mata(landmarks, INDEKS_MATA_KANAN, lebar, tinggi)
            mata_kiri = ambil_koordinat_mata(landmarks, INDEKS_MATA_KIRI, lebar, tinggi)

            gambar_mata(frame, mata_kanan)
            gambar_mata(frame, mata_kiri)

            status = "6 Landmark Mata Kiri & Kanan Terdeteksi"
            warna_teks = (0, 255, 0)
        else:
            status = "Wajah tidak terdeteksi"
            warna_teks = (0, 0, 255)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna_teks, 2)
        cv2.putText(
            frame,
            "Kuning: sudut p1,p4 | Merah: jarak vertikal | 'q' keluar",
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        cv2.imshow("Tahap 3 - Landmark Mata", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
