# cek_instalasi.py
# Mengecek apakah semua library dan file model sudah siap dipakai.
import os
import sys

print("Python      :", sys.version.split()[0])
print("Lokasi exe  :", sys.executable)

try:
    import cv2
    print("OpenCV      :", cv2.__version__)
except Exception as e:
    print("OpenCV      : GAGAL ->", e)

try:
    import numpy as np
    print("NumPy       :", np.__version__)
except Exception as e:
    print("NumPy       : GAGAL ->", e)

try:
    import pygame
    print("Pygame      :", pygame.version.ver)
except Exception as e:
    print("Pygame      : GAGAL ->", e)

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    print("MediaPipe   :", mp.__version__)
    print("FaceLandmarker tersedia:", hasattr(vision, "FaceLandmarker"))
except Exception as e:
    print("MediaPipe   : GAGAL ->", e)

# Cek file model Face Landmarker
folder_ini = os.path.dirname(os.path.abspath(__file__))
path_model = os.path.join(folder_ini, "models", "face_landmarker.task")
if os.path.exists(path_model):
    ukuran_mb = os.path.getsize(path_model) / (1024 * 1024)
    print(f"Model       : ADA ({ukuran_mb:.2f} MB)")

    # Coba muat model untuk memastikan file tidak rusak
    try:
        opsi = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=path_model),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        with vision.FaceLandmarker.create_from_options(opsi):
            print("Model       : berhasil dimuat")
    except Exception as e:
        print("Model       : GAGAL dimuat ->", e)
else:
    print("Model       : TIDAK ADA di", path_model)
