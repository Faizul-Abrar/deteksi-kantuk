# tahap4_ear.py
# Tahap 4: Menghitung Eye Aspect Ratio (EAR) dengan NumPy untuk mata kiri,
#          mata kanan, dan rata-ratanya secara real-time.

import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

# Urutan indeks 6 titik tiap mata: [p1, p2, p3, p4, p5, p6]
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
    """Mengubah 6 landmark mata menjadi array NumPy bertipe float ukuran (6, 2)."""
    titik = []
    for idx in daftar_indeks:
        lm = landmarks[idx]
        # Simpan dalam float (tanpa dibulatkan dulu) agar hitungan jarak lebih presisi
        titik.append([lm.x * lebar, lm.y * tinggi])
    return np.array(titik, dtype=np.float64)


def hitung_ear(titik_mata):
    """
    Menghitung Eye Aspect Ratio (EAR) dari 6 titik mata [p1, p2, p3, p4, p5, p6].
    Rumus: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    p1, p2, p3, p4, p5, p6 = titik_mata

    # Jarak Euclidean vertikal (tinggi bukaan kelopak mata)
    vertikal_1 = np.linalg.norm(p2 - p6)  # ||p2 - p6||
    vertikal_2 = np.linalg.norm(p3 - p5)  # ||p3 - p5||

    # Jarak Euclidean horizontal (lebar sudut mata)
    horizontal = np.linalg.norm(p1 - p4)  # ||p1 - p4||

    # Cegah error pembagian dengan nol jika deteksi titik menumpuk
    if horizontal == 0:
        return 0.0

    ear = (vertikal_1 + vertikal_2) / (2.0 * horizontal)
    return float(ear)


def gambar_mata(frame, titik_mata):
    """Menggambar kontur dan titik landmark mata ke layar."""
    kontur = titik_mata.astype(np.int32)
    cv2.polylines(frame, [kontur], isClosed=True, color=(0, 255, 0), thickness=1)
    for x, y in kontur:
        cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)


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

    print("[INFO] Coba buka mata normal lalu pejamkan mata, perhatikan nilai EAR.")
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

            # Hitung EAR masing-masing mata dan rata-ratanya
            ear_kanan = hitung_ear(mata_kanan)
            ear_kiri = hitung_ear(mata_kiri)
            ear_rata = (ear_kanan + ear_kiri) / 2.0

            gambar_mata(frame, mata_kanan)
            gambar_mata(frame, mata_kiri)

            cv2.putText(frame, f"EAR Rata-rata : {ear_rata:.3f}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"EAR Kanan     : {ear_kanan:.3f}", (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"EAR Kiri      : {ear_kiri:.3f}", (10, 96),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Wajah tidak terdeteksi", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Tahap 4 - Hitung EAR", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
