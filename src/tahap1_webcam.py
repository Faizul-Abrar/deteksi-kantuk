# tahap1_webcam.py
# Tahap 1: Membuka webcam dan menampilkan video real-time dengan OpenCV.

import cv2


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


def main():
    cap = buka_webcam()
    if cap is None:
        print("[ERROR] Webcam tidak bisa dibuka. Periksa izin kamera atau aplikasi lain.")
        return

    lebar = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    tinggi = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Resolusi kamera: {lebar}x{tinggi}")
    print("[INFO] Tekan tombol 'q' pada jendela video untuk keluar.")

    while True:
        berhasil, frame = cap.read()
        if not berhasil:
            print("[ERROR] Gagal membaca frame dari webcam.")
            break

        # Balik gambar secara horizontal agar seperti cermin
        frame = cv2.flip(frame, 1)

        # Tampilkan teks instruksi singkat di pojok kiri atas
        cv2.putText(
            frame,
            "Tahap 1: Webcam | Tekan 'q' untuk keluar",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        # Tampilkan frame ke jendela
        cv2.imshow("Tahap 1 - Webcam", frame)

        # Tunggu 1 ms; keluar jika tombol 'q' ditekan
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Lepas kamera dan tutup semua jendela dengan aman
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai dan kamera telah dilepas.")


if __name__ == "__main__":
    main()
