import os
import cv2
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.neighbors import KNeighborsClassifier
from streamlit_plotly_events import plotly_events

# =========================
# KONFIGURASI HALAMAN HP
# =========================
st.set_page_config(page_title="SpectraTani - Deteksi Buah", page_icon="🍌", layout="centered")

DATASET_DIR = r"Dataset Tingkat Kematangan Buah"
IMG_SIZE = (128, 128)
JUMLAH_TETANGGA_K = 5

BATAS_AMAN_PESTISIDA = 2.0
BATAS_WASPADA_PESTISIDA = 5.0
BATAS_MENTAH = 35.0
BATAS_SEDANG = 70.0

# =========================
# FUNGSI ANALISIS CITRA
# =========================
def proses_gambar_array(img_bgr):
    img_bgr = cv2.resize(img_bgr, IMG_SIZE)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Masking Objek Pisang
    lower_buah = np.array([5, 25, 30])
    upper_buah = np.array([100, 255, 255])
    mask_buah = cv2.inRange(img_hsv, lower_buah, upper_buah)
    kernel = np.ones((7, 7), np.uint8)
    mask_buah = cv2.morphologyEx(mask_buah, cv2.MORPH_CLOSE, kernel)

    if cv2.countNonZero(mask_buah) == 0:
        mask_buah = np.ones((IMG_SIZE[1], IMG_SIZE[0]), dtype=np.uint8) * 255

    # 2. Deteksi Residu Visual
    lower_residu = np.array([0, 0, 140])
    upper_residu = np.array([180, 65, 245])
    mask_residu = cv2.bitwise_and(cv2.inRange(img_hsv, lower_residu, upper_residu), mask_buah)

    total_buah = cv2.countNonZero(mask_buah)
    total_residu = cv2.countNonZero(mask_residu)
    persen_residu = (total_residu / total_buah * 100) if total_buah > 0 else 0.0

    # 3. Skor Kematangan Numerik (0 - 100%)
    piksel_buah = img_rgb[mask_buah > 0]
    mean_r = np.mean(piksel_buah[:, 0])
    mean_g = np.mean(piksel_buah[:, 1])
    indeks_rg = (mean_r - mean_g) / (mean_r + mean_g + 1e-6)
    skor_kematangan = float(np.clip(((indeks_rg + 0.15) / 0.35) * 100, 0, 100))

    # 4. Fitur Histogram KNN
    hist_h = cv2.calcHist([img_hsv], [0], mask_buah, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([img_hsv], [1], mask_buah, [8], [0, 256]).flatten()
    hist_r = cv2.calcHist([img_rgb], [0], mask_buah, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([img_rgb], [1], mask_buah, [16], [0, 256]).flatten()
    hist_b = cv2.calcHist([img_rgb], [2], mask_buah, [16], [0, 256]).flatten()

    fitur = np.concatenate([hist_h, hist_s, hist_r, hist_g, hist_b])
    fitur = fitur / (np.linalg.norm(fitur) + 1e-6)

    return fitur, img_rgb, mask_buah, mask_residu, persen_residu, skor_kematangan

# =========================
# TRAINING MODEL (DI-CACHE AGAR CEPAT DI HP)
# =========================
@st.cache_resource
def latih_model():
    X_train, y_train = [], []
    nama_kelas = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    for label_idx, kelas in enumerate(nama_kelas):
        folder_kelas = os.path.join(DATASET_DIR, kelas)
        for nama_file in os.listdir(folder_kelas):
            if nama_file.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                img = cv2.imread(os.path.join(folder_kelas, nama_file))
                if img is not None:
                    fitur, _, _, _, _, _ = proses_gambar_array(img)
                    X_train.append(fitur)
                    y_train.append(label_idx)

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    k_aktif = min(JUMLAH_TETANGGA_K, len(X_train))
    model = KNeighborsClassifier(n_neighbors=k_aktif, weights="distance", metric="euclidean")
    model.fit(X_train, y_train)
    return model, nama_kelas

# =========================
# TAMPILAN ANTARMUKA (UI) HP
# =========================
st.title("🍌 SpectraTani Mobile")
st.caption("Analisis Kematangan, Indikasi Residu Pestisida, & Kelayakan Konsumsi Pisang")

if not os.path.exists(DATASET_DIR):
    st.error(f"Folder dataset '{DATASET_DIR}' tidak ditemukan!")
    st.stop()

model_knn, nama_kelas = latih_model()

# Pilihan Input di HP: Kamera Langsung atau Galeri
metode_input = st.radio("Pilih Sumber Gambar:", ["📁 Upload dari Galeri", "📷 Ambil Foto Kamera HP"], horizontal=True)

file_gambar = None
if metode_input == "📷 Ambil Foto Kamera HP":
    file_gambar = st.camera_input("Arahkan kamera ke buah pisang")
else:
    file_gambar = st.file_uploader("Pilih foto pisang (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])

if file_gambar is not None:
    # Baca bytes gambar ke OpenCV
    file_bytes = np.asarray(bytearray(file_gambar.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    fitur, img_rgb, mask_buah, mask_residu, persen_residu, skor_kematangan = proses_gambar_array(img_bgr)

    # Prediksi KNN
    pred_idx = model_knn.predict(fitur.reshape(1, -1))[0]
    confidence = model_knn.predict_proba(fitur.reshape(1, -1))[0][pred_idx] * 100
    hasil_knn = nama_kelas[pred_idx]

    # Evaluasi Batas Kematangan
    if skor_kematangan <= BATAS_MENTAH:
        ket_matang = f"Mentah (0–{BATAS_MENTAH:.0f}%)"
    elif skor_kematangan <= BATAS_SEDANG:
        ket_matang = f"Sedang ({BATAS_MENTAH+1:.0f}–{BATAS_SEDANG:.0f}%)"
    else:
        ket_matang = f"Matang (>{BATAS_SEDANG:.0f}%)"

    # Evaluasi Batas Aman Pestisida
    if persen_residu < BATAS_AMAN_PESTISIDA:
        status_pestisida = "AMAN DIKONSUMSI"
        faktor_aman = 100.0
    elif persen_residu <= BATAS_WASPADA_PESTISIDA:
        status_pestisida = "WASPADA (Cuci Bersih)"
        faktor_aman = max(0.0, 100.0 - (persen_residu * 6))
    else:
        status_pestisida = "TIDAK AMAN (> 5%)"
        faktor_aman = max(0.0, 100.0 - (persen_residu * 10))

    # Hitung Persentase Layak Dimakan
    if skor_kematangan <= BATAS_MENTAH:
        faktor_kematangan = 40.0 + (skor_kematangan / BATAS_MENTAH) * 30.0
    else:
        faktor_kematangan = 70.0 + ((skor_kematangan - BATAS_MENTAH) / (100.0 - BATAS_MENTAH)) * 30.0

    persen_layak = float(np.clip((faktor_kematangan * 0.5) + (faktor_aman * 0.5), 0, 100))

    # Kartu Hasil Utama
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Kematangan", f"{hasil_knn}", f"{skor_kematangan:.1f}% • {ket_matang}")
    col2.metric("Residu Pestisida", f"{persen_residu:.2f}%", status_pestisida)
    col3.metric("Layak Dimakan", f"{persen_layak:.1f}%", f"Akurasi KNN: {confidence:.0f}%")

    # Grafik Spektrum Interaktif (Ketuk/Klik garis warna untuk memunculkan dot di foto)
    st.subheader("📊 Spektrum RGB Interaktif")
    st.info("👆 **Ketuk (klik) garis Merah, Hijau, atau Biru** pada grafik di bawah untuk menandai titik pikselnya pada foto pisang!")

    fig_spec = go.Figure()
    warna_list = [("Red", "red", 0), ("Green", "green", 1), ("Blue", "blue", 2)]
    for nama_w, kode_w, idx_c in warna_list:
        hist = cv2.calcHist([img_rgb], [idx_c], mask_buah, [256], [0, 256]).flatten()
        fig_spec.add_trace(go.Scatter(
            x=list(range(256)), y=hist, mode="lines", name=nama_w, line=dict(color=kode_w, width=2.5)
        ))

    fig_spec.update_layout(
        xaxis_title="Intensitas Warna (0-255)",
        yaxis_title="Jumlah Piksel",
        margin=dict(l=10, r=10, t=20, b=10),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    titik_diklik = plotly_events(fig_spec, click_event=True, hover_event=False)

    # Tampilkan Foto Input (+ Titik Dot jika grafik diklik) & Peta Residu
    img_tampil = img_rgb.copy()
    keterangan_foto = "Foto Input (RGB)"

    if titik_diklik:
        curve_idx = titik_diklik[0]["curveNumber"]
        intensitas_klik = int(titik_diklik[0]["x"])
        nama_w, kode_w, idx_c = warna_list[curve_idx]

        # Warna dot RGB
        dot_rgb = (255, 0, 0) if idx_c == 0 else ((0, 255, 0) if idx_c == 1 else (0, 120, 255))

        kondisi = (np.abs(img_rgb[:, :, idx_c].astype(np.int16) - intensitas_klik) <= 3) & (mask_buah > 0)
        ys, xs = np.where(kondisi)
        if len(xs) > 300:
            pilih = np.random.choice(len(xs), 300, replace=False)
            xs, ys = xs[pilih], ys[pilih]

        for x, y in zip(xs, ys):
            cv2.circle(img_tampil, (int(x), int(y)), radius=2, color=dot_rgb, thickness=-1)

        keterangan_foto = f"Titik {nama_w} (Intensitas ~{intensitas_klik}) [{len(xs)} piksel]"

    tab1, tab2 = st.tabs(["🖼️ Deteksi Titik Spektrum", "🧪 Pemetaan Area Residu"])
    with tab1:
        st.image(img_tampil, caption=keterangan_foto, use_container_width=True)
    with tab2:
        overlay = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_buah)
        overlay[mask_residu > 0] = [255, 0, 0]
        st.image(overlay, caption=f"Area Merah = Indikasi Residu ({persen_residu:.2f}%)", use_container_width=True)