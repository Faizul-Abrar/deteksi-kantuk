# tahap8_ui.py
# Tahap 8: Antarmuka (UI) sederhana dan rapi untuk sistem deteksi kantuk real-time.
#          Menampilkan video, landmark mata, nilai EAR, status NORMAL/MENGANTUK,
#          durasi mata tertutup (dengan progress bar), dan indikator alarm.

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
COOLDOWN_ALARM = 1.2       # detik


def buat_suara_alarm(volume=0.9):
    """Membuat bunyi alarm darurat 3 pulsa cepat (buzzer) menggunakan NumPy."""
    pygame.mixer.init(frequency=44100, size=-16, channels=2)
    sample_rate, _, jumlah_channel = pygame.mixer.get_init()

    def buat_pulsa(frekuensi, durasi_dtk):
        n = int(sample_rate * durasi_dtk)
        t = np.linspace(0, durasi_dtk, n, endpoint=False)
        sinyal = (
            0.65 * np.sin(2.0 * np.pi * frekuensi * t)
            + 0.25 * np.sin(2.0 * np.pi * (frekuensi * 1.5) * t)
            + 0.10 * np.sin(2.0 * np.pi * (frekuensi * 2.0) * t)
        )
        sinyal = np.tanh(sinyal * 2.2) * volume
        fade = int(sample_rate * 0.005)
        if fade > 0 and n > 2 * fade:
            sinyal[:fade] *= np.linspace(0.0, 1.0, fade)
            sinyal[-fade:] *= np.linspace(1.0, 0.0, fade)
        return sinyal

    jeda = np.zeros(int(sample_rate * 0.07), dtype=np.float64)
    gelombang = np.concatenate([
        buat_pulsa(1600, 0.16), jeda,
        buat_pulsa(2200, 0.16), jeda,
        buat_pulsa(1600, 0.18),
    ])
    data_int16 = np.clip(gelombang * 32767, -32768, 32767).astype(np.int16)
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


def gambar_ui(frame, wajah_ada, ear, threshold, durasi, batas_durasi, status, alarm_aktif):
    """Menggambar panel informasi semi-transparan, progress bar durasi, dan indikator alarm."""
    tinggi, lebar, _ = frame.shape

    # 1. Panel atas semi-transparan agar teks selalu terbaca di segala latar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (lebar, 108), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, tinggi - 30), (lebar, tinggi), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # 2. Warna status utama
    if not wajah_ada:
        warna_status = (0, 180, 255)  # Oranye
    elif status == "MENGANTUK":
        warna_status = (0, 0, 255)    # Merah
    else:
        warna_status = (0, 220, 0)    # Hijau

    # 3. Kiri atas: Status & EAR
    cv2.putText(frame, f"STATUS: {status}", (15, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna_status, 2)
    teks_ear = f"EAR: {ear:.3f} (Batas: {threshold:.3f})" if wajah_ada else "EAR: -"
    cv2.putText(frame, teks_ear, (15, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1)
    cv2.putText(frame, f"Durasi Tutup: {durasi:.2f} / {batas_durasi:.1f} dtk", (15, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    # 4. Kanan atas: Badge indikator alarm
    badge_x1, badge_y1 = lebar - 175, 14
    badge_x2, badge_y2 = lebar - 15, 50
    warna_badge = (0, 0, 220) if alarm_aktif else (70, 70, 70)
    teks_badge = "ALARM: AKTIF" if alarm_aktif else "ALARM: MATI"
    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), warna_badge, -1)
    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (220, 220, 220), 1)
    cv2.putText(frame, teks_badge, (badge_x1 + 14, badge_y1 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # 5. Kanan bawah panel atas: Progress bar durasi mata tertutup
    bar_x1, bar_y1 = lebar - 175, 68
    bar_lebar, bar_tinggi = 160, 18
    rasio = min(1.0, durasi / batas_durasi) if batas_durasi > 0 else 0.0
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_lebar, bar_y1 + bar_tinggi), (90, 90, 90), 1)
    if rasio > 0:
        warna_bar = (0, 0, 255) if rasio >= 1.0 else (0, 200, 255)
        cv2.rectangle(
            frame,
            (bar_x1 + 1, bar_y1 + 1),
            (bar_x1 + int((bar_lebar - 2) * rasio), bar_y1 + bar_tinggi - 1),
            warna_bar,
            -1,
        )

    # 6. Bingkai merah peringatan di sekeliling video saat alarm aktif
    if alarm_aktif:
        cv2.rectangle(frame, (3, 3), (lebar - 4, tinggi - 4), (0, 0, 255), 6)

    # 7. Footer bantuan tombol
    cv2.putText(
        frame,
        "Deteksi Kantuk (EAR + Face Landmarker)  |  [t] Tes Alarm  |  [q] Keluar",
        (15, tinggi - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 200, 200),
        1,
    )


def main():
    try:
        suara_alarm = buat_suara_alarm()
    except Exception as e:
        print(f"[PERINGATAN] Audio tidak tersedia ({e}).")
        suara_alarm = None

    try:
        landmarker = buat_landmarker()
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
            wajah_ada = True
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

            if durasi_tertutup >= BATAS_DURASI_KANTUK:
                status = "MENGANTUK"
                alarm_aktif = True
                if suara_alarm is not None and (sekarang - waktu_alarm_terakhir >= COOLDOWN_ALARM):
                    suara_alarm.play()
                    waktu_alarm_terakhir = sekarang
            else:
                status = "NORMAL"
                if alarm_aktif:
                    if suara_alarm is not None:
                        suara_alarm.stop()
                    alarm_aktif = False

            warna_mata = (0, 0, 255) if status == "MENGANTUK" else (0, 255, 0)
            for mata in (mata_kanan, mata_kiri):
                kontur = mata.astype(np.int32)
                cv2.polylines(frame, [kontur], True, warna_mata, 1)
                for x, y in kontur:
                    cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)
        else:
            wajah_ada = False
            ear = 0.0
            waktu_mata_mulai_tutup = None
            durasi_tertutup = 0.0
            status = "WAJAH TIDAK TERDETEKSI"
            if alarm_aktif and suara_alarm is not None:
                suara_alarm.stop()
            alarm_aktif = False

        gambar_ui(
            frame,
            wajah_ada,
            ear,
            EAR_THRESHOLD,
            durasi_tertutup,
            BATAS_DURASI_KANTUK,
            status,
            alarm_aktif,
        )

        cv2.imshow("Tahap 8 - UI Deteksi Kantuk", frame)

        tombol = cv2.waitKey(1) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("t") and suara_alarm is not None:
            suara_alarm.play()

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
