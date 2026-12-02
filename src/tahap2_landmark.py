# tahap2_landmark.py
# Tahap 2: Deteksi wajah dan titik landmark menggunakan MediaPipe Face Landmarker (penerus Face Mesh).

import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Path otomatis ke file model: deteksi-kantuk/models/face_landmarker.task
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")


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
        num_faces=1,  # Hanya 1 pengendara
        output_face_blendshapes=False,  # Tidak dipakai agar lebih ringan
    )
    return vision.FaceLandmarker.create_from_options(opsi)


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

        # OpenCV memakai BGR, sedangkan MediaPipe membutuhkan RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Hitung timestamp dalam milidetik dan pastikan selalu naik
        timestamp_ms = int((time.perf_counter() - waktu_mulai) * 1000)
        if timestamp_ms <= timestamp_sebelumnya:
            timestamp_ms = timestamp_sebelumnya + 1
        timestamp_sebelumnya = timestamp_ms

        # Deteksi landmark wajah pada frame ini
        hasil = landmarker.detect_for_video(mp_image, timestamp_ms)

        if hasil.face_landmarks:
            # Ambil daftar landmark wajah pertama (indeks 0)
            landmarks = hasil.face_landmarks[0]
            jumlah_titik = len(landmarks)

            # Gambar semua titik landmark wajah (koordinat ternormalisasi 0..1 -> piksel)
            for lm in landmarks:
                x = int(lm.x * lebar)
                y = int(lm.y * tinggi)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            status = f"Wajah terdeteksi ({jumlah_titik} titik)"
            warna_teks = (0, 255, 0)
        else:
            status = "Wajah tidak terdeteksi"
            warna_teks = (0, 0, 255)

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna_teks, 2)
        cv2.imshow("Tahap 2 - Face Landmarker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
