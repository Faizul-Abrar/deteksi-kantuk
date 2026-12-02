# tahap7_alarm.py
# Tahap 7: Menambahkan alarm suara menggunakan Pygame dengan bunyi yang dibuat
#          langsung dari NumPy, dilengkapi cooldown dan berhenti saat mata terbuka.

import os
import time
import cv2
import numpy as np
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

INDEKS_MATA_KANAN = [33, 160, 158, 133, 153, 144]
INDEKS_MATA_KIRI = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.22
BATAS_DURASI_KANTUK = 2.0  # detik
COOLDOWN_ALARM = 1.2       # jeda minimum antar siklus alarm (detik)


def buat_suara_alarm(volume=0.9):
    """
    Membuat bunyi alarm darurat 3 pulsa cepat ('BIP-BIP-BIP!') bernada tinggi
    (1600 Hz & 2400 Hz) dengan harmonik menggunakan NumPy agar lantang di speaker laptop.
    """
    pygame.mixer.init(frequency=44100, size=-16, channels=2)
    sample_rate, _, jumlah_channel = pygame.mixer.get_init()

    def buat_pulsa(frekuensi, durasi_dtk):
        n = int(sample_rate * durasi_dtk)
        t = np.linspace(0, durasi_dtk, n, endpoint=False)
        # Gabungan nada utama + harmonik agar tajam dan jauh lebih lantang dari sinus murni
        sinyal = (
            0.65 * np.sin(2.0 * np.pi * frekuensi * t)
            + 0.25 * np.sin(2.0 * np.pi * (frekuensi * 1.5) * t)
            + 0.10 * np.sin(2.0 * np.pi * (frekuensi * 2.0) * t)
        )
        # Sedikit soft-clipping agar suara lebih "menggigit" seperti buzzer mobil
        sinyal = np.tanh(sinyal * 2.2) * volume

        # Fade-in/fade-out 5 ms agar tidak ada bunyi kretek
        fade = int(sample_rate * 0.005)
        if fade > 0 and n > 2 * fade:
            sinyal[:fade] *= np.linspace(0.0, 1.0, fade)
            sinyal[-fade:] *= np.linspace(1.0, 0.0, fade)
        return sinyal

    jeda = np.zeros(int(sample_rate * 0.07), dtype=np.float64)

    # Pola 3 pulsa cepat: 1600 Hz -> 2200 Hz -> 1600 Hz (total ~0.65 detik)
    gelombang = np.concatenate([
        buat_pulsa(1600, 0.16), jeda,
        buat_pulsa(2200, 0.16), jeda,
        buat_pulsa(1600, 0.18),
    ])

    data_int16 = np.clip(gelombang * 32767, -32768, 32767).astype(np.int16)

    # Sesuaikan dengan jumlah channel audio Windows (stereo = 2 channel)
    if jumlah_channel == 2:
        data_int16 = np.column_stack((data_int16, data_int16))

    return pygame.mixer.Sound(buffer=data_int16.tobytes())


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
        suara_alarm = buat_suara_alarm()
        print("[OK] Alarm Pygame (gelombang NumPy) siap digunakan.")
    except Exception as e:
        print(f"[PERINGATAN] Audio gagal diinisialisasi ({e}). Program berjalan tanpa suara.")
        suara_alarm = None

    try:
        landmarker = buat_landmarker()
        print("[OK] MediaPipe Face Landmarker berhasil dimuat.")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model: {e}")
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        return

    cap = buka_webcam()
    if cap is None:
        print("[ERROR] Webcam tidak bisa dibuka.")
        landmarker.close()
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        return

    waktu_mata_mulai_tutup = None
    durasi_tertutup = 0.0
    waktu_alarm_terakhir = 0.0
    alarm_aktif = False

    print("[INFO] Pejamkan mata >= 2 detik untuk menguji alarm. Buka mata untuk mematikan.")
    print("[INFO] Tekan tombol 't' untuk tes bunyi alarm manual, atau 'q' untuk keluar.")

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

            if ear < EAR_THRESHOLD:
                if waktu_mata_mulai_tutup is None:
                    waktu_mata_mulai_tutup = sekarang
                durasi_tertutup = sekarang - waktu_mata_mulai_tutup
            else:
                waktu_mata_mulai_tutup = None
                durasi_tertutup = 0.0

            # Logika pemicu dan penghenti alarm
            if durasi_tertutup >= BATAS_DURASI_KANTUK:
                status = "INDIKASI MENGANTUK!"
                warna_status = (0, 0, 255)
                alarm_aktif = True

                # Bunyikan alarm jika sudah melewati waktu cooldown
                if suara_alarm is not None and (sekarang - waktu_alarm_terakhir >= COOLDOWN_ALARM):
                    suara_alarm.play()
                    waktu_alarm_terakhir = sekarang
            else:
                status = "NORMAL"
                warna_status = (0, 255, 0)
                if alarm_aktif:
                    # Hentikan suara segera saat mata kembali terbuka
                    if suara_alarm is not None:
                        suara_alarm.stop()
                    alarm_aktif = False

            for mata in (mata_kanan, mata_kiri):
                cv2.polylines(frame, [mata.astype(np.int32)], True, warna_status, 1)

            teks_alarm = "ALARM: AKTIF" if alarm_aktif else "ALARM: MATI"
            warna_alarm = (0, 0, 255) if alarm_aktif else (200, 200, 200)

            cv2.putText(frame, f"Status : {status}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna_status, 2)
            cv2.putText(frame, f"EAR    : {ear:.3f} | Durasi: {durasi_tertutup:.2f} dtk", (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, teks_alarm, (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, warna_alarm, 2)
        else:
            waktu_mata_mulai_tutup = None
            durasi_tertutup = 0.0
            if alarm_aktif and suara_alarm is not None:
                suara_alarm.stop()
            alarm_aktif = False
            cv2.putText(frame, "Wajah tidak terdeteksi", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(frame, "Tombol: [t] tes bunyi alarm | [q] keluar", (10, tinggi - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Tahap 7 - Alarm Suara Pygame", frame)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("t") and suara_alarm is not None:
            suara_alarm.play()
            print("[INFO] Tes bunyi alarm manual.")

    if suara_alarm is not None:
        suara_alarm.stop()
    if pygame.mixer.get_init():
        pygame.mixer.quit()
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
