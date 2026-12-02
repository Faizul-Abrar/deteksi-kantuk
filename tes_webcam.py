# tes_webcam.py
# Mencoba membuka webcam dengan beberapa backend, lalu menampilkan video.
# Tekan 'q' untuk keluar.
import cv2

# Urutan percobaan: (indeks kamera, backend, nama)
percobaan = [
    (0, cv2.CAP_DSHOW, "CAP_DSHOW indeks 0"),
    (0, cv2.CAP_MSMF, "CAP_MSMF indeks 0"),
    (1, cv2.CAP_DSHOW, "CAP_DSHOW indeks 1"),
]

cap = None
for indeks, backend, nama in percobaan:
    c = cv2.VideoCapture(indeks, backend)
    ok, _ = c.read() if c.isOpened() else (False, None)
    if ok:
        print("Webcam berhasil dibuka dengan", nama)
        cap = c
        break
    c.release()
    print("Gagal:", nama)

if cap is None:
    print("Tidak ada webcam yang bisa dibuka. Cek izin kamera di Settings > Privacy > Camera.")
    raise SystemExit(1)

lebar = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
tinggi = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Resolusi: {lebar}x{tinggi}. Tekan 'q' untuk keluar.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Frame gagal dibaca, berhenti.")
        break
    frame = cv2.flip(frame, 1)  # efek cermin supaya lebih natural
    cv2.putText(frame, "Tes webcam - tekan q", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Tes Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Kamera dilepas dengan aman.")
