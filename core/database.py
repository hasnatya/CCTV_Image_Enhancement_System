import sqlite3
import os
from datetime import datetime

DB_DIR = os.path.join("data", "db")
DB_PATH = os.path.join(DB_DIR, "cctv_analytics.db")

def get_connection():
    """Fungsi untuk membuat koneksi ke database SQLite dengan penanganan eror folder Windows."""
    # Jika folder db belum ada sebagai direktori, baru kita buat
    if not os.path.isdir(DB_DIR):
        try:
            os.makedirs(DB_DIR, exist_ok=True)
        except FileExistsError:
            # Jika ternyata ada file bernama 'db' yang menjegal, hapus file itu lalu buat foldernya
            if os.path.isfile(DB_DIR):
                os.remove(DB_DIR)
            os.makedirs(DB_DIR, exist_ok=True)
            
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Tabel Master Proyek
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tb_proyek (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nama_video TEXT NOT NULL,
        tanggal_upload TEXT NOT NULL
    );
    """)
    
    # 2. Tabel Analitik (Sudah ditambahkan kolom parameter input)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tb_analitik (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        proyek_id INTEGER NOT NULL,
        frame_name TEXT NOT NULL,
        resolution TEXT,             -- Tambahan untuk resolusi gambar (cth: "1280x720")
        
        -- Parameter & Skor Evaluasi 1 (Noise Reduction)
        noise_type TEXT,             -- Gaussian / Salt & Pepper
        noise_intensity REAL,        -- Persentase intensitas noise (slider)
        kernel_size INTEGER,         -- Ukuran kernel: 3, 5, 7, dst (slider)
        metode_filter TEXT,          -- Median / Gaussian / Hybrid A / Hybrid B
        mse_score REAL,
        psnr_score REAL,
        
        -- Parameter & Skor Evaluasi 2 (CCTV Enhancement)
        clip_limit REAL,             -- Clip limit CLAHE (slider)
        sharpen_strength REAL,       -- Strength sharpen (slider)
        contrast REAL,
        entropy REAL,
        edge_density REAL,
        
        path_hasil TEXT,             -- Lokasi file gambar final setelah ditiap proses
        FOREIGN KEY (proyek_id) REFERENCES tb_proyek(id) ON DELETE CASCADE
    );
    """)
    
    conn.commit()
    conn.close()

def insert_proyek(nama_video):
    conn = get_connection()
    cursor = conn.cursor()
    waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO tb_proyek (nama_video, tanggal_upload) VALUES (?, ?);",
        (nama_video, waktu_sekarang)
    )
    proyek_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return proyek_id

def insert_analitik(proyek_id, frame_name, resolution, 
                    noise_type, noise_intensity, kernel_size, metode_filter, mse, psnr, 
                    clip_limit, sharpen_strength, contrast, entropy, edge_density, path_hasil):
    """Menyimpan seluruh konfigurasi parameter beserta hasil skornya ke database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
    INSERT INTO tb_analitik (
        proyek_id, frame_name, resolution, 
        noise_type, noise_intensity, kernel_size, metode_filter, mse_score, psnr_score, 
        clip_limit, sharpen_strength, contrast, entropy, edge_density, path_hasil
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (proyek_id, frame_name, resolution, 
          noise_type, noise_intensity, kernel_size, metode_filter, mse, psnr, 
          clip_limit, sharpen_strength, contrast, entropy, edge_density, path_hasil))
    
    conn.commit()
    conn.close()

def get_all_proyek():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, nama_video, tanggal_upload FROM tb_proyek ORDER BY id DESC;")
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_analitik_by_proyek(proyek_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT frame_name, resolution, noise_type, noise_intensity, kernel_size, metode_filter, 
           mse_score, psnr_score, clip_limit, sharpen_strength, contrast, entropy, edge_density, path_hasil 
    FROM tb_analitik 
    WHERE proyek_id = ?;
    """, (proyek_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def delete_proyek(proyek_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM tb_proyek WHERE id = ?;", (proyek_id,))
    conn.commit()
    conn.close()