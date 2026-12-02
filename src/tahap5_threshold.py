# tahap5_threshold.py
# Tahap 5: Menentukan status mata terbuka/tertutup menggunakan threshold EAR
#          dilengkapi mode kalibrasi sederhana (rekam mata terbuka & tertutup).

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

# Nilai threshold awal sementara (akan diperbarui otomatis setelah kalibrasi)
THRESHOLD_AWAL = 0.22
DURASI_REKAM_KALIBRASI = 3.0  # detik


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


def cetak_statistik_kalibrasi(sampel_terbuka, sampel_tertutup):
    """Menampilkan statistik kalibrasi di terminal dan menghitung rekomendasi threshold."""
    print("\n=== HASIL KALIBRASI EAR ===")
    if sampel_terbuka:
        arr_o = np.array(sampel_terbuka)
        print(
            f"Mata TERBUKA  (n={len(arr_o):3d}) -> "
            f"rata-rata: {arr_o.mean():.3f} | std: {arr_o.std():.3f} | "
            f"min: {arr_o.min():.3f} | maks: {arr_o.max():.3f}"
        )
    if sampel_tertutup:
        arr_c = np.array(sampel_tertutup)
        print(
            f"Mata TERTUTUP (n={len(arr_c):3d}) -> "
            f"rata-rata: {arr_c.mean():.3f} | std: {arr_c.std():.3f} | "
            f"min: {arr_c.min():.3f} | maks: {arr_c.max():.3f}"
        )

    if sampel_terbuka and sampel_tertutup:
        rata_terbuka = float(np.mean(sampel_terbuka))
        rata_tertutup = float(np.mean(sampel_tertutup))
        # Titik tengah antara rata-rata mata terbuka dan tertutup
        rekomendasi = (rata_terbuka + rata_tertutup) / 2.0
        print(f"--> Rekomendasi Threshold EAR: {rekomendasi:.3f}")
        print("===========================\n")
        return rekomendasi

    print("===========================\n")
    return None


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

    print("[INFO] Kontrol keyboard di jendela video:")
    print("       'o' = rekam EAR mata TERBUKA (3 detik)")
    print("       'c' = rekam EAR mata TERTUTUP (3 detik)")
    print("       'r' = reset data kalibrasi")
    print("       'q' = keluar")

    threshold = THRESHOLD_AWAL
    sampel_terbuka = []
    sampel_tertutup = []
    mode_rekam = None  # None, "terbuka", atau "tertutup"
    waktu_mulai_rekam = 0.0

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

            # Gambar kontur mata
            for mata in (mata_kanan, mata_kiri):
                cv2.polylines(frame, [mata.astype(np.int32)], True, (0, 255, 0), 1)

            # Simpan sampel jika sedang dalam mode rekam kalibrasi
            if mode_rekam == "terbuka":
                sampel_terbuka.append(ear)
            elif mode_rekam == "tertutup":
                sampel_tertutup.append(ear)

            # Klasifikasi sederhana berdasarkan threshold
            if ear < threshold:
                status_mata = "MATA TERTUTUP"
                warna_status = (0, 0, 255)
            else:
                status_mata = "MATA TERBUKA"
                warna_status = (0, 255, 0)

            cv2.putText(frame, f"EAR: {ear:.3f} | Threshold: {threshold:.3f}", (10, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Status: {status_mata}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna_status, 2)
        else:
            cv2.putText(frame, "Wajah tidak terdeteksi", (10, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        # Cek apakah durasi rekam kalibrasi (3 detik) sudah selesai
        if mode_rekam is not None:
            sisa = DURASI_REKAM_KALIBRASI - (sekarang - waktu_mulai_rekam)
            if sisa > 0:
                teks_rekam = f"Merekam MATA {mode_rekam.upper()}... {sisa:.1f} dtk"
                cv2.putText(frame, teks_rekam, (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                print(f"[OK] Selesai merekam mata {mode_rekam}.")
                mode_rekam = None
                rekomendasi = cetak_statistik_kalibrasi(sampel_terbuka, sampel_tertutup)
                if rekomendasi is not None:
                    threshold = rekomendasi

        # Panduan tombol di bagian bawah layar
        cv2.putText(
            frame,
            "Tombol: [o] rekam terbuka | [c] rekam tertutup | [r] reset | [q] keluar",
            (10, tinggi - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
        )

        cv2.imshow("Tahap 5 - Threshold & Kalibrasi EAR", frame)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("o") and mode_rekam is None:
            sampel_terbuka = []
            mode_rekam = "terbuka"
            waktu_mulai_rekam = time.perf_counter()
            print("[INFO] Mulai merekam MATA TERBUKA selama 3 detik...")
        elif tombol == ord("c") and mode_rekam is None:
            sampel_tertutup = []
            mode_rekam = "tertutup"
            waktu_mulai_rekam = time.perf_counter()
            print("[INFO] Pejamkan mata! Merekam MATA TERTUTUP selama 3 detik...")
        elif tombol == ord("r") and mode_rekam is None:
            sampel_terbuka = []
            sampel_tertutup = []
            threshold = THRESHOLD_AWAL
            print(f"[INFO] Kalibrasi di-reset. Threshold kembali ke {THRESHOLD_AWAL:.3f}")

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
