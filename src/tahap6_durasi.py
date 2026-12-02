# tahap6_durasi.py
# Tahap 6: Menghitung durasi mata tertutup (dalam detik) agar kedipan normal
#          tidak dianggap kantuk, dengan batas durasi yang dapat diatur.

import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

INDEKS_MATA_KANAN = [33, 160, 158, 133, 153, 144]
INDEKS_MATA_KIRI = [362, 385, 387, 263, 373, 380]

# Sesuaikan EAR_THRESHOLD dengan hasil kalibrasi Tahap 5 kamu
EAR_THRESHOLD = 0.22
# Batas durasi mata tertutup (detik) untuk dianggap indikasi kantuk
# Kedipan normal sekitar 0.1 - 0.4 detik, jadi tidak akan memicu status MENGANTUK
BATAS_DURASI_AWAL = 2.0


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
    """Mengubah 6 landmark mata menjadi array NumPy float berukuran (6, 2)."""
    return np.array(
        [[landmarks[idx].x * lebar, landmarks[idx].y * tinggi] for idx in daftar_indeks],
        dtype=np.float64,
    )


def hitung_ear(titik_mata):
    """Menghitung Eye Aspect Ratio (EAR) dari 6 titik mata."""
    p1, p2, p3, p4, p5, p6 = titik_mata
    vertikal_1 = np.linalg.norm(p2 - p6)
    vertikal_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.0
    return float((vertikal_1 + vertikal_2) / (2.0 * horizontal))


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

    batas_durasi = BATAS_DURASI_AWAL
    waktu_mata_mulai_tutup = None
    durasi_tertutup = 0.0

    print(f"[INFO] EAR Threshold: {EAR_THRESHOLD:.3f} | Batas Durasi: {batas_durasi:.1f} detik")
    print("[INFO] Kontrol: '+'/'-' ubah batas durasi | 'q' keluar")

    waktu_mulai = time.perf_counter()
    timestamp_sebelumnya = -1

    while True:
        berhasil, frame = cap.read()
        if not berhasil:
            print("[ERROR] Gagal membaca frame dari webcam.")
            break

        frame = cv2.flip(frame, 1)
        tinggi, lebar, _ = frame.shape
        sekarang = time.perf_counter()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int((sekarang - waktu_mulai) * 1000)
        if timestamp_ms <= timestamp_sebelumnya:
            timestamp_ms = timestamp_sebelumnya + 1
        timestamp_sebelumnya = timestamp_ms

        hasil = landmarker.detect_for_video(mp_image, timestamp_ms)

        if hasil.face_landmarks:
            landmarks = hasil.face_landmarks[0]
            mata_kanan = ambil_koordinat_mata(landmarks, INDEKS_MATA_KANAN, lebar, tinggi)
            mata_kiri = ambil_koordinat_mata(landmarks, INDEKS_MATA_KIRI, lebar, tinggi)
            ear = (hitung_ear(mata_kanan) + hitung_ear(mata_kiri)) / 2.0

            # Logika timer berbasis waktu nyata (detik)
            if ear < EAR_THRESHOLD:
                if waktu_mata_mulai_tutup is None:
                    waktu_mata_mulai_tutup = sekarang
                durasi_tertutup = sekarang - waktu_mata_mulai_tutup
            else:
                # Mata terbuka kembali -> reset timer
                waktu_mata_mulai_tutup = None
                durasi_tertutup = 0.0

            # Keputusan status kantuk berdasarkan durasi (bukan satu frame)
            if durasi_tertutup >= batas_durasi:
                status = "INDIKASI MENGANTUK!"
                warna_status = (0, 0, 255)
            else:
                status = "NORMAL"
                warna_status = (0, 255, 0)

            for mata in (mata_kanan, mata_kiri):
                cv2.polylines(frame, [mata.astype(np.int32)], True, warna_status, 1)

            cv2.putText(frame, f"Status : {status}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, warna_status, 2)
            cv2.putText(frame, f"EAR    : {ear:.3f} (Batas: {EAR_THRESHOLD:.3f})", (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"Durasi : {durasi_tertutup:.2f} / {batas_durasi:.1f} dtk", (10, 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        else:
            # Reset timer jika wajah hilang dari kamera
            waktu_mata_mulai_tutup = None
            durasi_tertutup = 0.0
            cv2.putText(frame, "Wajah tidak terdeteksi", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(
            frame,
            "Tombol: [+] tambah durasi | [-] kurangi durasi | [q] keluar",
            (10, tinggi - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        cv2.imshow("Tahap 6 - Timer Durasi Mata Tertutup", frame)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol in (ord("+"), ord("=")):
            batas_durasi = round(min(5.0, batas_durasi + 0.5), 1)
            print(f"[INFO] Batas durasi diubah menjadi: {batas_durasi:.1f} detik")
        elif tombol == ord("-"):
            batas_durasi = round(max(0.5, batas_durasi - 0.5), 1)
            print(f"[INFO] Batas durasi diubah menjadi: {batas_durasi:.1f} detik")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
