# main.py
# Tahap 9 (Final): Sistem Deteksi Indikasi Kantuk pada Pengendara Secara Real-Time
#                  Menggunakan Eye Aspect Ratio (EAR), OpenCV, dan
#                  MediaPipe Face Landmarker (penerus Face Mesh).
#
# Catatan: Sistem ini hanya mendeteksi indikasi kantuk dari kondisi mata,
#          bukan alat diagnosis medis dan bukan jaminan keselamatan berkendara.

import os
import time
import cv2
import numpy as np
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- KONFIGURASI DEFAULT ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_landmarker.task")

# Indeks 6 landmark tiap mata [p1, p2, p3, p4, p5, p6]
INDEKS_MATA_KANAN = [33, 160, 158, 133, 153, 144]
INDEKS_MATA_KIRI = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD_AWAL = 0.22       # Bisa dikalibrasi ulang langsung lewat tombol 'o' & 'c'
BATAS_DURASI_AWAL = 2.0         # Detik mata tertutup untuk memicu indikasi kantuk
COOLDOWN_ALARM = 1.2            # Jeda antar bunyi alarm (detik)
DURASI_KALIBRASI = 3.0          # Lama perekaman sampel kalibrasi (detik)
MAKS_FRAME_GAGAL = 15           # Batas toleransi frame kamera gagal berturut-turut
NAMA_JENDELA = "Deteksi Kantuk Real-Time (EAR)"


def buat_suara_alarm(volume=0.9):
    """Membuat bunyi alarm buzzer 3 pulsa cepat (1600-2200 Hz) menggunakan NumPy."""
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
    """Membuka webcam dengan urutan backend yang stabil untuk Windows 11."""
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
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {MODEL_PATH}\n"
            "Pastikan face_landmarker.task sudah tersimpan di folder models/."
        )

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
    """Menghitung Eye Aspect Ratio (EAR) dari 6 titik mata [p1..p6]."""
    p1, p2, p3, p4, p5, p6 = titik_mata
    vertikal_1 = np.linalg.norm(p2 - p6)
    vertikal_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.0
    return float((vertikal_1 + vertikal_2) / (2.0 * horizontal))


def cetak_kalibrasi(sampel_terbuka, sampel_tertutup):
    """Menampilkan statistik kalibrasi dan mengembalikan rekomendasi threshold."""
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
        rekomendasi = float((np.mean(sampel_terbuka) + np.mean(sampel_tertutup)) / 2.0)
        print(f"--> Threshold EAR diperbarui menjadi: {rekomendasi:.3f}")
        print("===========================\n")
        return rekomendasi
    print("===========================\n")
    return None


def gambar_ui(
    frame, wajah_ada, ear, threshold, durasi, batas_durasi,
    status, alarm_aktif, fps, info_kalibrasi
):
    """Menggambar panel informasi, progress bar durasi, indikator alarm, dan footer."""
    tinggi, lebar, _ = frame.shape

    # Panel atas & bawah semi-transparan
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (lebar, 112), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, tinggi - 30), (lebar, tinggi), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    if not wajah_ada:
        warna_status = (0, 180, 255)
    elif status == "MENGANTUK":
        warna_status = (0, 0, 255)
    else:
        warna_status = (0, 220, 0)

    # Kiri atas: Status, EAR, Durasi
    cv2.putText(frame, f"STATUS: {status}", (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, warna_status, 2)
    teks_ear = f"EAR: {ear:.3f} (Batas: {threshold:.3f})" if wajah_ada else f"EAR: - (Batas: {threshold:.3f})"
    cv2.putText(frame, teks_ear, (14, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1)
    cv2.putText(frame, f"Durasi Tutup: {durasi:.2f} / {batas_durasi:.1f} dtk  |  FPS: {fps:.0f}", (14, 94),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    # Kanan atas: Indikator alarm
    badge_w = 158
    badge_x1 = max(220, lebar - badge_w - 14)
    badge_x2 = lebar - 14
    warna_badge = (0, 0, 220) if alarm_aktif else (70, 70, 70)
    teks_badge = "ALARM: AKTIF" if alarm_aktif else "ALARM: MATI"
    cv2.rectangle(frame, (badge_x1, 14), (badge_x2, 48), warna_badge, -1)
    cv2.rectangle(frame, (badge_x1, 14), (badge_x2, 48), (220, 220, 220), 1)
    cv2.putText(frame, teks_badge, (badge_x1 + 12, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    # Progress bar durasi mata tertutup
    bar_x1, bar_y1, bar_h = badge_x1, 66, 18
    bar_w = badge_x2 - badge_x1
    rasio = min(1.0, durasi / batas_durasi) if batas_durasi > 0 else 0.0
    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (100, 100, 100), 1)
    if rasio > 0:
        warna_bar = (0, 0, 255) if rasio >= 1.0 else (0, 200, 255)
        cv2.rectangle(
            frame,
            (bar_x1 + 1, bar_y1 + 1),
            (bar_x1 + int((bar_w - 2) * rasio), bar_y1 + bar_h - 1),
            warna_bar,
            -1,
        )

    # Notifikasi mode kalibrasi (jika aktif)
    if info_kalibrasi:
        cv2.putText(frame, info_kalibrasi, (14, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2)

    # Bingkai merah saat alarm aktif
    if alarm_aktif:
        cv2.rectangle(frame, (3, 3), (lebar - 4, tinggi - 4), (0, 0, 255), 6)

    # Footer kontrol
    cv2.putText(
        frame,
        "[o]/[c] Kalibrasi  |  [+]/[-] Durasi  |  [t] Tes Alarm  |  [r] Reset  |  [q] Keluar",
        (14, tinggi - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (205, 205, 205),
        1,
    )


def main():
    cap = None
    landmarker = None
    suara_alarm = None

    try:
        # 1. Inisialisasi audio (jika gagal, tetap lanjut dengan peringatan visual)
        try:
            suara_alarm = buat_suara_alarm()
            print("[OK] Alarm suara siap.")
        except Exception as e:
            print(f"[PERINGATAN] Audio tidak tersedia ({e}). Berjalan tanpa suara.")

        # 2. Inisialisasi MediaPipe Face Landmarker
        landmarker = buat_landmarker()
        print("[OK] MediaPipe Face Landmarker berhasil dimuat.")

        # 3. Buka webcam
        cap = buka_webcam()
        if cap is None:
            print("[ERROR] Webcam tidak ditemukan atau sedang dipakai aplikasi lain.")
            return

        threshold = EAR_THRESHOLD_AWAL
        batas_durasi = BATAS_DURASI_AWAL
        sampel_terbuka = []
        sampel_tertutup = []
        mode_rekam = None
        waktu_mulai_rekam = 0.0

        waktu_mata_mulai_tutup = None
        durasi_tertutup = 0.0
        waktu_alarm_terakhir = 0.0
        alarm_aktif = False

        waktu_mulai = time.perf_counter()
        waktu_frame_lalu = waktu_mulai
        fps = 0.0
        timestamp_sebelumnya = -1
        hitung_frame_gagal = 0

        print("\n[INFO] Sistem berjalan. Kontrol tombol di jendela video:")
        print("       o / c : kalibrasi EAR mata terbuka / tertutup (3 detik)")
        print("       + / - : ubah batas durasi kantuk")
        print("       t     : tes bunyi alarm")
        print("       r     : reset kalibrasi & durasi ke default")
        print("       q/ESC : keluar aman\n")

        while True:
            berhasil, frame = cap.read()
            if not berhasil or frame is None:
                hitung_frame_gagal += 1
                if hitung_frame_gagal >= MAKS_FRAME_GAGAL:
                    print("[ERROR] Kamera terputus (gagal membaca frame berulang kali).")
                    break
                continue
            hitung_frame_gagal = 0

            frame = cv2.flip(frame, 1)
            tinggi, lebar, _ = frame.shape
            sekarang = time.perf_counter()

            # Hitung FPS (halus dengan exponential moving average)
            dt = sekarang - waktu_frame_lalu
            waktu_frame_lalu = sekarang
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            # Deteksi landmark dengan MediaPipe Face Landmarker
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

                # Kumpulkan sampel jika sedang kalibrasi
                if mode_rekam == "terbuka":
                    sampel_terbuka.append(ear)
                elif mode_rekam == "tertutup":
                    sampel_tertutup.append(ear)

                # Jangan bunyikan alarm saat sedang kalibrasi
                if mode_rekam is None:
                    if ear < threshold:
                        if waktu_mata_mulai_tutup is None:
                            waktu_mata_mulai_tutup = sekarang
                        durasi_tertutup = sekarang - waktu_mata_mulai_tutup
                    else:
                        waktu_mata_mulai_tutup = None
                        durasi_tertutup = 0.0

                    if durasi_tertutup >= batas_durasi:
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
                else:
                    status = "KALIBRASI"
                    waktu_mata_mulai_tutup = None
                    durasi_tertutup = 0.0
                    if alarm_aktif and suara_alarm is not None:
                        suara_alarm.stop()
                    alarm_aktif = False

                # Gambar kontur & titik mata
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

            # Cek progres mode kalibrasi
            info_kalibrasi = ""
            if mode_rekam is not None:
                sisa = DURASI_KALIBRASI - (sekarang - waktu_mulai_rekam)
                if sisa > 0:
                    info_kalibrasi = f"Merekam MATA {mode_rekam.upper()}... {sisa:.1f} dtk"
                else:
                    print(f"[OK] Selesai merekam mata {mode_rekam}.")
                    mode_rekam = None
                    rekomendasi = cetak_kalibrasi(sampel_terbuka, sampel_tertutup)
                    if rekomendasi is not None:
                        threshold = rekomendasi

            gambar_ui(
                frame, wajah_ada, ear, threshold, durasi_tertutup,
                batas_durasi, status, alarm_aktif, fps, info_kalibrasi
            )
            cv2.imshow(NAMA_JENDELA, frame)

            # Baca tombol keyboard
            tombol = cv2.waitKey(1) & 0xFF
            if tombol in (ord("q"), 27):  # 'q' atau ESC
                break
            elif tombol == ord("o") and mode_rekam is None:
                sampel_terbuka = []
                mode_rekam = "terbuka"
                waktu_mulai_rekam = time.perf_counter()
                print("[INFO] Merekam MATA TERBUKA selama 3 detik...")
            elif tombol == ord("c") and mode_rekam is None:
                sampel_tertutup = []
                mode_rekam = "tertutup"
                waktu_mulai_rekam = time.perf_counter()
                print("[INFO] Pejamkan mata! Merekam MATA TERTUTUP selama 3 detik...")
            elif tombol == ord("r") and mode_rekam is None:
                sampel_terbuka = []
                sampel_tertutup = []
                threshold = EAR_THRESHOLD_AWAL
                batas_durasi = BATAS_DURASI_AWAL
                print(f"[INFO] Reset ke default (Threshold={threshold:.3f}, Durasi={batas_durasi:.1f} dtk)")
            elif tombol in (ord("+"), ord("=")):
                batas_durasi = round(min(5.0, batas_durasi + 0.5), 1)
                print(f"[INFO] Batas durasi: {batas_durasi:.1f} detik")
            elif tombol == ord("-"):
                batas_durasi = round(max(0.5, batas_durasi - 0.5), 1)
                print(f"[INFO] Batas durasi: {batas_durasi:.1f} detik")
            elif tombol == ord("t") and suara_alarm is not None:
                suara_alarm.play()

            # Keluar aman jika pengguna menutup jendela lewat tombol 'X'
            if cv2.getWindowProperty(NAMA_JENDELA, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Dihentikan oleh pengguna (Ctrl+C).")
    except Exception as e:
        print(f"[ERROR] Terjadi gangguan tak terduga: {e}")
    finally:
        # Pastikan semua resource dilepas dengan aman walau terjadi error
        if suara_alarm is not None:
            suara_alarm.stop()
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        if landmarker is not None:
            landmarker.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Kamera, model, dan audio telah dilepas dengan aman.")


if __name__ == "__main__":
    main()
