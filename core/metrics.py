import numpy as np
import cv2

# =====================================================================
# METRIK EVALUASI 1: NOISE REDUCTION (REFERENSI BERDASARKAN CITRA ASLI)
# =====================================================================

def calculate_mse(img_original, img_filtered):
    """Menghitung Mean Squared Error antara citra asli dan citra hasil filtering."""
    # Pastikan ukuran kedua citra sama persis
    if img_original.shape != img_filtered.shape:
        img_filtered = cv2.resize(img_filtered, (img_original.shape[1], img_original.shape[0]))
        
    # Ubah ke float64 agar tidak terjadi overflow saat pengurangan
    diff = img_original.astype(np.float64) - img_filtered.astype(np.float64)
    mse = np.mean(diff ** 2)
    return float(mse)

def calculate_psnr(img_original, img_filtered):
    """Menghitung Peak Signal-to-Noise Ratio dalam satuan dB."""
    mse = calculate_mse(img_original, img_filtered)
    if mse == 0:
        return float('inf') # Jika MSE 0, artinya citra identik sempurna
        
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return float(psnr)


# =====================================================================
# METRIK EVALUASI 2: CCTV ENHANCEMENT (TANPA REFERENSI CITRA ASLI)
# =====================================================================

def calculate_contrast(img):
    """Menghitung RMS Contrast menggunakan standar deviasi nilai intensitas piksel."""
    return float(np.std(img))

def calculate_entropy(img):
    """Menghitung Shannon Entropy untuk mengukur kekayaan informasi citra."""
    # Hitung histogram frekuensi kemunculan intensitas piksel (0-255)
    hist, _ = np.histogram(img.ravel(), bins=256, range=(0, 256))
    # Ubah menjadi nilai probabilitas
    prob = hist / hist.sum()
    # Ambil nilai probabilitas yang lebih dari 0 untuk menghindari log(0)
    prob = prob[prob > 0]
    
    # Rumus Shannon Entropy
    entropy = -np.sum(prob * np.log2(prob))
    return float(entropy)

def calculate_edge_density(img):
    """Menghitung kerapatan tepi (Edge Density) menggunakan metode Canny Edge Detection."""
    # Deteksi tepi menggunakan algoritma Canny
    edges = cv2.Canny(img, 100, 200)
    # Hitung jumlah piksel putih (nilai 255) yang merepresentasikan tepi objek
    edge_pixels = np.sum(edges == 255)
    # Total seluruh piksel pada citra
    total_pixels = img.size
    
    # Rasio persentase kerapatan tepi
    density = (edge_pixels / total_pixels) * 100
    return float(density)