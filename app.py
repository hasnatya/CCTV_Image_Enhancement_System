import streamlit as st
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from core.database import (
    init_db, insert_proyek, insert_analitik, 
    get_all_proyek, get_analitik_by_proyek, delete_proyek
)
from core.processing import (
    extract_frames, add_gaussian_noise, add_salt_and_pepper_noise, 
    apply_filtering, apply_clahe, apply_sharpening
)
from core.metrics import (
    calculate_mse, calculate_psnr, calculate_contrast, 
    calculate_entropy, calculate_edge_density
)

st.set_page_config(page_title="📹 UNESA Cyber CCTV Analytics", layout="wide")
init_db()

TEMP_DIR = os.path.join("data", "temp_frames")
OUTPUT_DIR = os.path.join("data", "output_frames")
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

if "menu_aktif" not in st.session_state:
    st.session_state["menu_aktif"] = "Opsi 1: Upload Citra"
if "proyek_id" not in st.session_state:
    st.session_state["proyek_id"] = None
if "nama_video" not in st.session_state:
    st.session_state["nama_video"] = ""
if "frame_paths" not in st.session_state:
    st.session_state["frame_paths"] = []
if "selected_histori_id" not in st.session_state:
    st.session_state["selected_histori_id"] = None

def pindah_halaman(nama_menu):
    st.session_state["menu_aktif"] = nama_menu
    st.rerun()

st.sidebar.title("📹 CCTV Dashboard")
st.sidebar.markdown("**S1 Teknik Informatika UNESA**")
st.sidebar.write("---")
pilihan_menu = ["Opsi 1: Upload Citra", "Opsi 2: Proses Filtering", "Opsi 3: Histori Analitik"]

idx_default = pilihan_menu.index(st.session_state["menu_aktif"])
menu_samping = st.sidebar.radio("Pilih Menu:", pilihan_menu, index=idx_default)

if menu_samping != st.session_state["menu_aktif"]:
    st.session_state["menu_aktif"] = menu_samping
    st.rerun()


# ==========================================
# MENU 1: UPLOAD CITRA (VIDEO & FOTO)
# ==========================================
if st.session_state["menu_aktif"] == "Opsi 1: Upload Citra":
    st.header("1️⃣ Upload Citra Uji (Video / Foto CCTV)")
    
    with st.container(border=True):
        # EKSTENSI DIPERLUAS: Bisa video maupun foto tunggal
        uploaded_file = st.file_uploader(
            "Pilih file video atau foto CCTV...", 
            type=["mp4", "avi", "mov", "jpg", "jpeg", "png"]
        )
        
        if uploaded_file is not None:
            # Cek tipe file berdasarkan eksistensi ekstensi
            file_ext = os.path.splitext(uploaded_file.name)[1].lower()
            is_video = file_ext in [".mp4", ".avi", ".mov"]
            
            st.info(f"📁 File Berhasil Dimuat: {uploaded_file.name} ({'Video' if is_video else 'Foto/Image'})")
            
            label_tombol = "Proses & Pecah Video menjadi 10 Frame" if is_video else "Proses & Daftarkan Foto Analisis"
            
            if st.button(label_tombol, type="primary", use_container_width=True):
                with st.spinner("Sedang memproses dokumen uji..."):
                    # 1. Daftarkan proyek ke database master
                    proyek_id = insert_proyek(uploaded_file.name)
                    st.session_state["proyek_id"] = proyek_id
                    st.session_state["nama_video"] = uploaded_file.name
                    
                    proyek_frame_dir = os.path.join(TEMP_DIR, f"proyek_{proyek_id}")
                    os.makedirs(proyek_frame_dir, exist_ok=True)
                    
                    # 2. Kondisional cara simpan file
                    if is_video:
                        # Jika Video: Potong jadi 10 frame grayscale lewat OpenCV core
                        video_path = os.path.join(TEMP_DIR, uploaded_file.name)
                        with open(video_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        frame_paths = extract_frames(video_path, proyek_frame_dir, max_frames=10)
                        st.session_state["frame_paths"] = frame_paths
                        msg_sukses = "🎉 Berhasil Mengekstrak 10 Frame dari Video!"
                    else:
                        # Jika Foto: Langsung baca buffer file, ubah ke Grayscale, dan simpan sebagai 1 frame tunggal
                        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                        img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
                        
                        frame_name = f"snapshot_{uploaded_file.name}"
                        if not frame_name.lower().endswith('.png'):
                            frame_name = os.path.splitext(frame_name)[0] + ".png"
                            
                        frame_path = os.path.join(proyek_frame_dir, frame_name)
                        cv2.imwrite(frame_path, img_gray)
                        
                        st.session_state["frame_paths"] = [frame_path]
                        msg_sukses = "🎉 Berhasil Memuat & Mengonversi Foto Uji ke Grayscale!"
                
                @st.dialog("Notifikasi")
                def sukses_upload_dialog():
                    st.success(msg_sukses)
                    c_b1, c_b2 = st.columns(2)
                    if c_b1.button("Balik Upload", use_container_width=True):
                        st.rerun()
                    if c_b2.button("Lanjut ke-2 (Proses)", type="primary", use_container_width=True):
                        pindah_halaman("Opsi 2: Proses Filtering")
                sukses_upload_dialog()


# ==========================================
# MENU 2: PROSES FILTERING
# ==========================================
elif st.session_state["menu_aktif"] == "Opsi 2: Proses Filtering":
    st.header("2️⃣ Dashboard Pemrosesan & Filtering")
    
    if not st.session_state["frame_paths"]:
        st.warning("⚠️ Kamu belum upload data di Opsi 1.")
    else:
        st.subheader(f"🗂️ File Aktif: {st.session_state['nama_video']}")
        
        skenario = st.selectbox(
            "🎯 Pilih Skenario Target Output:",
            ["Skenario A: Uji Simulasi Noise (Sesuai Batasan Teori Proposal)", 
             "Skenario B: Penjernihan Kamera CCTV Riil (Direct High-Pass Enhancement)"]
        )
        
        col_param1, col_param2 = st.columns(2)
        with col_param1:
            with st.container(border=True):
                st.markdown("### 🎛️ Parameter Jalur Filter")
                if "Skenario A" in skenario:
                    noise_type = st.selectbox("Jenis Gangguan (Noise Buatan):", ["Gaussian", "Salt & Pepper"])
                    noise_intensity = st.slider("Intensitas Gangguan Noise (%):", 5, 100, 15)
                    kernel_size = st.slider("Ukuran Kernel Filter (Smoothing):", 3, 11, 3, step=2)
                    metode_filter = st.selectbox("Metode Filter Pilihan:", [
                        "Median", "Gaussian", "Gaussian - Median (Hybrid a)", "Median - Gaussian (Hybrid b)"
                    ])
                else:
                    st.info("💡 **Mode Riil Aktif:** Injeksi noise dinonaktifkan agar gambar asli yang buram tidak semakin rusak.")
                    noise_type = "None"
                    noise_intensity = 0
                    kernel_size = 0
                    metode_filter = "Direct Sharpener"
                
        with col_param2:
            with st.container(border=True):
                st.markdown("### ⚡ CCTV Enhancement (Mesin Penjernih)")
                clip_limit = st.slider("CLAHE Clip Limit (Keseimbangan Kontras Gelap):", 1.0, 10.0, 4.0, step=0.5)
                sharpen_strength = st.slider("Strength Sharpening (Penajaman Objek/Plat):", 0.0, 5.0, 2.5, step=0.1)
                
        st.write("---")
        
        # Penyesuaian Kolom Review Frame Biar Gak Kekecilan kalau Cuma 1 Foto
        total_data_frame = len(st.session_state["frame_paths"])
        st.markdown(f"##### 🎬 Daftar Citra Masukan ({total_data_frame} Item):")
        
        with st.container(height=180, border=True):
            num_cols = min(10, total_data_frame)
            cols_frame = st.columns(num_cols)
            for i, path in enumerate(st.session_state["frame_paths"]):
                img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                with cols_frame[i % num_cols]:
                    st.image(img_gray, caption=f"Item {i+1}", use_container_width=True)
                    
        st.write("---")
        
        if st.button("PROSES & JALANKAN PIPELINE CITRA", type="primary", use_container_width=True):
            p_bar = st.progress(0)
            status_t = st.empty()
            proyek_id = st.session_state["proyek_id"]
            
            proyek_output_dir = os.path.join(OUTPUT_DIR, f"proyek_{proyek_id}")
            os.makedirs(proyek_output_dir, exist_ok=True)
            
            for index, path in enumerate(st.session_state["frame_paths"]):
                frame_name = os.path.basename(path)
                status_t.text(f"Memproses data {index+1}/{total_data_frame}...")
                
                img_orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                h, w = img_orig.shape
                resolution = f"{w}x{h}"
                
                if "Skenario A" in skenario:
                    if noise_type == "Gaussian":
                        img_noisy = add_gaussian_noise(img_orig, noise_intensity)
                    else:
                        img_noisy = add_salt_and_pepper_noise(img_orig, noise_intensity)
                    img_filtered = apply_filtering(img_noisy, metode_filter, kernel_size)
                else:
                    img_noisy = img_orig.copy()
                    img_filtered = img_orig.copy()
                
                mse = calculate_mse(img_orig, img_filtered)
                psnr = calculate_psnr(img_orig, img_filtered)
                
                img_clahe = apply_clahe(img_filtered, clip_limit)
                img_final = apply_sharpening(img_clahe, sharpen_strength)
                
                contrast = calculate_contrast(img_final)
                entropy = calculate_entropy(img_final)
                edge_density = calculate_edge_density(img_final)
                
                path_hasil = os.path.join(proyek_output_dir, f"hasil_{frame_name}")
                cv2.imwrite(path_hasil, img_final)
                cv2.imwrite(os.path.join(proyek_output_dir, f"noisy_{frame_name}"), img_noisy)
                cv2.imwrite(os.path.join(proyek_output_dir, f"filtered_{frame_name}"), img_filtered)
                
                insert_analitik(
                    proyek_id, frame_name, resolution, noise_type, noise_intensity, kernel_size, 
                    metode_filter, mse, psnr, clip_limit, sharpen_strength, contrast, entropy, edge_density, path_hasil
                )
                p_bar.progress((index + 1) / total_data_frame)
                
            status_t.empty()
            p_bar.empty()
            
            @st.dialog("Sukses")
            def sukses_proses_dialog():
                st.success("🎉 Seluruh Citra Selesai Diproses!")
                if st.button("Lihat Hasil Analitik (Opsi 3)", type="primary", use_container_width=True):
                    st.session_state["selected_histori_id"] = proyek_id
                    pindah_halaman("Opsi 3: Histori Analitik")
            sukses_proses_dialog()


# ==========================================
# MENU 3: HISTORI ANALITIK
# ==========================================
else:
    st.header("3️⃣ Histori Analitik & Statistik")
    
    if st.session_state["selected_histori_id"] is not None:
        p_id = st.session_state["selected_histori_id"]
        rows = get_analitik_by_proyek(p_id)
        
        if st.button("⬅️ Keluar ke List Utama Histori", type="secondary"):
            st.session_state["selected_histori_id"] = None
            st.rerun()
            
        st.write("---")
        
        if not rows:
            st.error("Data tidak ditemukan.")
        else:
            sample = rows[0]
            st.markdown("#### 📌 Konfigurasi & Info Parameter")
            c_inf1, c_inf2, c_inf3, c_inf4 = st.columns(4)
            with c_inf1: st.metric(label="🖥️ Resolusi", value=sample[1])
            with c_inf2: st.metric(label="⚙️ Mode Operasi", value=sample[5], delta=f"Kernel {sample[4]}x{sample[4]}")
            with c_inf3: st.metric(label="🌗 CLAHE Clip", value=sample[8])
            with c_inf4: st.metric(label="⚔️ Sharpen Strength", value=sample[9])
            
            st.write("---")
            st.markdown("##### 📊 Tabel Hasil Evaluasi Kuantitatif:")
            tabel_data = [{
                "Nama Item": r[0], "Metode/Mode": r[5], "MSE (Eksperimen)": round(r[6], 2), "PSNR (dB)": round(r[7], 2),
                "Contrast (Visual)": round(r[10], 2), "Entropy": round(r[11], 2), "Edge Density %": round(r[12], 2)
            } for r in rows]
            st.dataframe(tabel_data, use_container_width=True)
            
            st.write("---")
            st.markdown("##### 🎬 Galeri Perbandingan Visual:")
            with st.container(height=600, border=True):
                for r in rows:
                    f_name = r[0]
                    p_out = os.path.join(OUTPUT_DIR, f"proyek_{p_id}")
                    p_in = os.path.join(TEMP_DIR, f"proyek_{p_id}")
                    
                    st.markdown(f"**🎯 {f_name}**")
                    img_orig = cv2.imread(os.path.join(p_in, f_name), cv2.IMREAD_GRAYSCALE)
                    img_noisy = cv2.imread(os.path.join(p_out, f"noisy_{f_name}"), cv2.IMREAD_GRAYSCALE)
                    img_filter = cv2.imread(os.path.join(p_out, f"filtered_{f_name}"), cv2.IMREAD_GRAYSCALE)
                    img_final = cv2.imread(r[13], cv2.IMREAD_GRAYSCALE)
                    
                    c1, c2, c3, c4 = st.columns(4)
                    c1.image(img_orig, caption="Original Citra", use_container_width=True)
                    
                    if r[5] == "Direct Sharpener":
                        c2.image(img_orig, caption="Noise Bypassed", use_container_width=True)
                        c3.image(img_orig, caption="Smoothing Bypassed", use_container_width=True)
                    else:
                        c2.image(img_noisy, caption=f"Added Noise ({r[2]})", use_container_width=True)
                        c3.image(img_filter, caption=f"Filtered ({r[5]})", use_container_width=True)
                        
                    c4.image(img_final, caption="🔥 Hasil Akhir (Jernih)", use_container_width=True)
                    
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 2))
                    ax1.hist(img_orig.ravel(), bins=256, range=(0,256), color='gray')
                    ax1.set_title("Histogram Sebelum (Original)")
                    ax2.hist(img_final.ravel(), bins=256, range=(0,256), color='#00FF66')
                    ax2.set_title("Histogram Sesudah (Final)")
                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown("---")
    else:
        st.subheader("📋 Daftar Riwayat Analisis CCTV")
        proyek_list = get_all_proyek()
        
        if not proyek_list:
            st.info("Belum ada riwayat pemrosesan. Silakan mulai di Menu Opsi 1.")
        else:
            with st.container(height=400, border=True):
                for p in proyek_list:
                    with st.container(border=True):
                        col_p1, col_p2, col_p3 = st.columns([5, 3, 2])
                        col_p1.markdown(f"### 📂 {p[1]}")
                        col_p2.write(f"📅 {p[2]}")
                        if col_p3.button("Lihat Detail Statistik 📊", key=f"view_{p[0]}", use_container_width=True):
                            st.session_state["selected_histori_id"] = p[0]
                            st.rerun()