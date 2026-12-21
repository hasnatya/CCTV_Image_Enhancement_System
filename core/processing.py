import cv2
import numpy as np
import os

# =====================================================================
# TAHAP 1: EKSTRAKSI FRAME DARI VIDEO
# =====================================================================

def extract_frames(video_path, output_dir, max_frames=10):
    """Memecah video CCTV menjadi minimal 10 frame grayscale secara merata."""
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        return []

    # Hitung interval agar 10 frame diambil secara merata dari awal sampai akhir video
    interval = max(1, total_frames // max_frames)
    
    frame_count = 0
    saved_count = 0
    saved_paths = []
    
    while cap.isOpened() and saved_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % interval == 0:
            # CCTV analitik umumnya menggunakan citra Grayscale (1-Channel)
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            frame_name = f"frame_{saved_count + 1}.png"
            frame_path = os.path.join(output_dir, frame_name)
            
            cv2.imwrite(frame_path, gray_frame)
            saved_paths.append(frame_path)
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    return saved_paths


# =====================================================================
# TAHAP 2: INJEKSI NOISE (EVALUASI 1)
# =====================================================================

def add_gaussian_noise(img, percentage):
    """Menambahkan Gaussian Noise berdasarkan persentase intensitas (0-100%)."""
    if percentage == 0:
        return img.copy()
        
    mean = 0
    # Skala standar deviasi berdasarkan persentase input slider
    sigma = (percentage / 100.0) * 255
    
    gauss = np.random.normal(mean, sigma, img.shape)
    noisy = img.astype(np.float64) + gauss
    
    # Clip nilai piksel agar tetap berada di rentang 0-255
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_salt_and_pepper_noise(img, percentage):
    """Menambahkan Salt & Pepper Noise berdasarkan persentase densitas (0-100%)."""
    if percentage == 0:
        return img.copy()
        
    noisy = img.copy()
    prob = percentage / 100.0
    
    # Tentukan jumlah piksel salt (putih) dan pepper (hitam)
    num_salt = np.ceil(prob * img.size * 0.5)
    num_pepper = np.ceil(prob * img.size * 0.5)
    
    # Injeksi Salt (255)
    coords = [np.random.randint(0, i, int(num_salt)) for i in img.shape]
    noisy[tuple(coords)] = 255
    
    # Injeksi Pepper (0)
    coords = [np.random.randint(0, i, int(num_pepper)) for i in img.shape]
    noisy[tuple(coords)] = 0
    
    return noisy


# =====================================================================
# TAHAP 3: FILTERING & HYBRID FILTER (EVALUASI 1)
# =====================================================================

def apply_filtering(img, method, kernel_size):
    """Menerapkan filter tunggal maupun hybrid berdasarkan input parameter."""
    # Siasati jika kernel genap, paksa jadi ganjil karena kernel filter butuh titik tengah
    if kernel_size % 2 == 0:
        kernel_size += 1
        
    if method == "Median":
        return cv2.medianBlur(img, kernel_size)
        
    elif method == "Gaussian":
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        
    elif method == "Gaussian - Median (Hybrid a)":
        # Jalankan Gaussian dulu, baru hasilnya di-Median
        gauss_blur = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        return cv2.medianBlur(gauss_blur, kernel_size)
        
    elif method == "Median - Gaussian (Hybrid b)":
        # Jalankan Median dulu, baru hasilnya di-Gaussian
        median_blur = cv2.medianBlur(img, kernel_size)
        return cv2.GaussianBlur(median_blur, (kernel_size, kernel_size), 0)
        
    return img.copy()


# =====================================================================
# TAHAP 4: CCTV ENHANCEMENT (EVALUASI 2)
# =====================================================================

def apply_clahe(img, clip_limit):
    """Meningkatkan kontras lokal menggunakan CLAHE."""
    # Menggunakan grid standar 8x8 untuk ubin pemrosesan lokal
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(img)

def apply_sharpening(img, strength):
    """Menajamkan tepi objek citra menggunakan teknik Unsharp Masking yang stabil."""
    if strength == 0:
        return img.copy()
        
    # Buat komponen blur sebagai referensi low-pass
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Rumus penajaman: Citra Asli + (Strength * (Citra Asli - Citra Blur))
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return sharpened