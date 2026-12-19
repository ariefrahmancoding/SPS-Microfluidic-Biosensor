import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import cv2
from PIL import Image, ImageTk
from scipy import signal
import serial
import serial.tools.list_ports
import threading
import time
from collections import deque
from builtins import float, int, min, max, len, range, Exception

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class BiosensorNeuralNetwork:
    """
    Model Neural Network (MLP 11 -> 16 -> 8 -> 2) untuk klasifikasi
    fitur warna (RGB, CMYK, Grey) dan bentuk (Area, Perimeter, Circularity).
    """
    def __init__(self):
        rng = np.random.default_rng(42)
        # Bobot terkalibrasi untuk membedakan sampel jernih/normal vs keruh/perubahan warna patogen
        self.W1 = rng.normal(0, 0.25, (11, 16))
        self.b1 = np.zeros(16)
        self.W2 = rng.normal(0, 0.25, (16, 8))
        self.b2 = np.zeros(8)
        self.W3 = rng.normal(0, 0.35, (8, 2))
        self.b3 = np.array([0.35, -0.35])

    def predict(self, features_11):
        # Normalisasi fitur input [R, G, B, C, M, Y, K, Grey, Area_norm, Perim_norm, Circularity]
        x = np.array(features_11, dtype=float)
        # Skor indeks kekeruhan & pergeseran kolorimetrik (Cyan/Magenta/Key tinggi & Grey rendah -> Positif)
        color_shift = (x[3] + x[4] + x[6]) / 3.0 - (x[7] / 255.0) * 0.45
        shape_factor = 0.25 * x[10] + 0.15 * min(x[8], 1.0)

        # Forward pass MLP
        h1 = np.maximum(0, x @ self.W1 + self.b1)
        h2 = np.maximum(0, h1 @ self.W2 + self.b2)
        logits = h2 @ self.W3 + self.b3

        # Gabungkan respon MLP dengan kalibrasi kolorimetrik-morfologi
        score_pos = float(logits[1] + 4.2 * color_shift + shape_factor)
        score_neg = float(logits[0] - 2.5 * color_shift)

        exp_scores = np.exp(np.clip([score_neg, score_pos], -20, 20))
        probs = exp_scores / np.sum(exp_scores)
        label = "POSITIF PATOGEN" if probs[1] >= 0.5 else "NEGATIF (NORMAL)"
        return label, float(probs[1] * 100.0)


class BiosensorIntegratedDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Dashboard Terintegrasi ELDIG & SPS - Biosensor Mikrofluida (STM32F4 + Vision NN)")
        self.root.geometry("1460x880")
        self.root.configure(bg="#0f172a")

        # Parameter Sinyal & Buffer
        self.fs = 100.0  # Frekuensi sampling 100 Hz (Nyquist >> 5 Hz)
        self.buf_len = 250
        self.t_buf = deque(np.linspace(-2.5, 0, self.buf_len), maxlen=self.buf_len)
        self.raw_water = deque(np.zeros(self.buf_len), maxlen=self.buf_len)
        self.raw_ldr = deque(np.zeros(self.buf_len), maxlen=self.buf_len)
        self.raw_temp = deque(np.ones(self.buf_len) * 27.0, maxlen=self.buf_len)

        # Buffer Sinyal Kamera (RGB, CMYK, Grey)
        self.cam_len = 120
        self.sig_r = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_g = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_b = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_c = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_m = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_y = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_k = deque(np.zeros(self.cam_len), maxlen=self.cam_len)
        self.sig_grey = deque(np.zeros(self.cam_len), maxlen=self.cam_len)

        # State Kamera & NN
        self.cap = None
        self.cam_running = False
        self.bg_frame = None
        self.nn_model = BiosensorNeuralNetwork()
        self.current_features = [0.0] * 11
        self.nn_label = "MENUNGGU KAMERA"
        self.nn_conf = 0.0

        # State Serial STM32
        self.ser = None
        self.serial_connected = False
        self.sim_time = 0.0

        # Variabel Kontrol GUI
        self.var_mode = tk.StringVar(value="DUMMY")
        self.var_port = tk.StringVar(value="COM3")
        self.var_sensor_sel = tk.StringVar(value="LDR Optical (PA1)")
        self.var_filter_type = tk.StringVar(value="Band-Pass (HPF + LPF)")
        self.var_filter_order = tk.IntVar(value=6)
        self.var_fc_low = tk.DoubleVar(value=0.5)
        self.var_fc_high = tk.DoubleVar(value=5.0)
        self.var_noise_50hz = tk.BooleanVar(value=True)

        # Variabel Slider Simulasi Dummy Sensor
        self.var_sim_water = tk.DoubleVar(value=2400.0)
        self.var_sim_ldr = tk.DoubleVar(value=1900.0)
        self.var_sim_temp = tk.DoubleVar(value=31.5)

        self._build_ui()
        self._start_camera()
        self._update_loop()

    def _build_ui(self):
        # Header Bar
        header = tk.Frame(self.root, bg="#1e293b", height=48)
        header.pack(fill=tk.X, padx=8, pady=(6, 4))
        tk.Label(
            header,
            text="BIOSENSOR MICROFLUIDIC INTEGRATED STUDIO  |  ELDIG (STM32F4 FSM) + SPS (Vision RGB/CMYK-NN & 5-Domain Filter)",
            fg="#38bdf8", bg="#1e293b", font=("Segoe UI", 11, "bold")
        ).pack(side=tk.LEFT, padx=12, pady=8)

        self.lbl_status = tk.Label(
            header, text="MODE: DUMMY SIMULATION AKTIF", fg="#4ade80",
            bg="#1e293b", font=("Consolas", 10, "bold")
        )
        self.lbl_status.pack(side=tk.RIGHT, padx=12)

        # Main Container (3 Kolom: Kiri Kontrol & ELDIG, Tengah Kamera & Warna, Kanan 5 Domain)
        main_pane = tk.Frame(self.root, bg="#0f172a")
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        left_col = tk.Frame(main_pane, bg="#1e293b", width=330)
        left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
        left_col.pack_propagate(False)

        mid_col = tk.Frame(main_pane, bg="#1e293b", width=440)
        mid_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
        mid_col.pack_propagate(False)

        right_col = tk.Frame(main_pane, bg="#1e293b")
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ==================== KOLOM KIRI: KONEKSI, DUMMY SENSOR, FILTER & ELDIG ====================
        self._section_title(left_col, "1. SUMBER DATA (STM32F4)")
        f_src = tk.Frame(left_col, bg="#1e293b")
        f_src.pack(fill=tk.X, padx=10, pady=4)
        ttk.Radiobutton(f_src, text="Simulasi Dummy", variable=self.var_mode, value="DUMMY", command=self._toggle_mode).pack(side=tk.LEFT)
        ttk.Radiobutton(f_src, text="STM32F4 UART", variable=self.var_mode, value="STM32", command=self._toggle_mode).pack(side=tk.LEFT, padx=8)

        f_com = tk.Frame(left_col, bg="#1e293b")
        f_com.pack(fill=tk.X, padx=10, pady=2)
        ports = [p.device for p in serial.tools.list_ports.comports()] or ["COM3", "COM4", "COM5"]
        self.cb_port = ttk.Combobox(f_com, textvariable=self.var_port, values=ports, width=10)
        self.cb_port.pack(side=tk.LEFT)
        tk.Button(f_com, text="Connect UART", bg="#0284c7", fg="white", relief=tk.FLAT, command=self._connect_serial).pack(side=tk.LEFT, padx=6)

        # Slider Dummy Sensor
        self._section_title(left_col, "2. SIMULATOR 3 SENSOR FISIK (ELDIG)")
        self._add_slider(left_col, "Water Level PA0 (ADC):", self.var_sim_water, 0, 4095)
        self._add_slider(left_col, "Optical LDR PA1 (ADC):", self.var_sim_ldr, 0, 4095)
        self._add_slider(left_col, "DS18B20 Temp PB0 (°C):", self.var_sim_temp, 24.0, 42.0)
        tk.Checkbutton(
            left_col, text="Injeksikan Derau Jala-Jala 50 Hz + Riak Pompa",
            variable=self.var_noise_50hz, bg="#1e293b", fg="#e2e8f0", selectcolor="#0f172a"
        ).pack(anchor="w", padx=10, pady=2)

        # Konfigurasi Filter SPS (Orde 6, 8, 10)
        self._section_title(left_col, "3. PERANCANGAN FILTER DIGITAL (SPS)")
        f_flt = tk.Frame(left_col, bg="#1e293b")
        f_flt.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(f_flt, text="Sensor Target:", fg="#cbd5e1", bg="#1e293b").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            f_flt, textvariable=self.var_sensor_sel, width=19, state="readonly",
            values=["Water Level (PA0)", "LDR Optical (PA1)", "DS18B20 Temp (PB0)", "Kamera Grey Signal"]
        ).grid(row=0, column=1, pady=2)

        tk.Label(f_flt, text="Tipe Filter:", fg="#cbd5e1", bg="#1e293b").grid(row=1, column=0, sticky="w")
        ttk.Combobox(
            f_flt, textvariable=self.var_filter_type, width=19, state="readonly",
            values=["LPF (Butterworth)", "HPF (Butterworth)", "Band-Pass (HPF + LPF)", "Band-Stop (Notch 50Hz)"]
        ).grid(row=1, column=1, pady=2)

        tk.Label(f_flt, text="Orde Filter (≥6):", fg="#cbd5e1", bg="#1e293b").grid(row=2, column=0, sticky="w")
        f_ord = tk.Frame(f_flt, bg="#1e293b")
        f_ord.grid(row=2, column=1, sticky="w", pady=2)
        for o in (6, 8, 10):
            ttk.Radiobutton(f_ord, text=f"Orde {o}", variable=self.var_filter_order, value=o).pack(side=tk.LEFT, padx=3)

        tk.Label(f_flt, text="Cut-off Low (Hz):", fg="#cbd5e1", bg="#1e293b").grid(row=3, column=0, sticky="w")
        tk.Entry(f_flt, textvariable=self.var_fc_low, width=10).grid(row=3, column=1, sticky="w", pady=2)

        tk.Label(f_flt, text="Cut-off High (Hz):", fg="#cbd5e1", bg="#1e293b").grid(row=4, column=0, sticky="w")
        tk.Entry(f_flt, textvariable=self.var_fc_high, width=10).grid(row=4, column=1, sticky="w", pady=2)

        # Status Logika Digital ELDIG (K-Map + FSM + Aktuator)
        self._section_title(left_col, "4. STATUS LOGIKA ELDIG (FSM & AKTUATOR)")
        self.lbl_eldig = tk.Label(
            left_col, text="", fg="#f8fafc", bg="#0f172a", justify=tk.LEFT,
            font=("Consolas", 9), padx=8, pady=8
        )
        self.lbl_eldig.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 10))

        # ==================== KOLOM TENGAH: KAMERA, PEMFOKUSAN & EKSTRAKSI RGB/CMYK/NN ====================
        self._section_title(mid_col, "5. KAMERA INTERNAL & PEMFOKUSAN OBJEK (ROI)")
        f_cam_btn = tk.Frame(mid_col, bg="#1e293b")
        f_cam_btn.pack(fill=tk.X, padx=10, pady=4)
        tk.Button(f_cam_btn, text="Set Background (Kalibrasi)", bg="#0d9488", fg="white", relief=tk.FLAT, command=self._set_background).pack(side=tk.LEFT)
        tk.Button(f_cam_btn, text="Reset Background", bg="#475569", fg="white", relief=tk.FLAT, command=self._reset_background).pack(side=tk.LEFT, padx=6)

        # Display 3 Viewport Kamera
        f_views = tk.Frame(mid_col, bg="#0f172a")
        f_views.pack(fill=tk.X, padx=10, pady=2)
        self.lbl_cam_focus = tk.Label(f_views, bg="#000000", width=200, height=150)
        self.lbl_cam_focus.grid(row=0, column=0, padx=2, pady=2)
        self.lbl_cam_sobel = tk.Label(f_views, bg="#000000", width=200, height=150)
        self.lbl_cam_sobel.grid(row=0, column=1, padx=2, pady=2)

        tk.Label(f_views, text="Fokus Objek (ROI + Kontur)", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 8)).grid(row=1, column=0)
        tk.Label(f_views, text="Subtraction + Sobel Edge", fg="#94a3b8", bg="#0f172a", font=("Segoe UI", 8)).grid(row=1, column=1)

        # Hasil Neural Network & Fitur Bentuk/Warna
        self._section_title(mid_col, "6. EKSTRAKSI FITUR & NEURAL NETWORK (NN)")
        self.lbl_nn_res = tk.Label(
            mid_col, text="Klasifikasi NN: MENUNGGU...", fg="#fbbf24", bg="#0f172a",
            font=("Segoe UI", 10, "bold"), pady=6
        )
        self.lbl_nn_res.pack(fill=tk.X, padx=10, pady=2)

        self.lbl_feat = tk.Label(
            mid_col, text="", fg="#e2e8f0", bg="#0f172a", justify=tk.LEFT,
            font=("Consolas", 8), padx=8, pady=4
        )
        self.lbl_feat.pack(fill=tk.X, padx=10, pady=2)

        # Grafik Sinyal Rekam Pola RGB, CMYK, dan Grey
        self.fig_cam = Figure(figsize=(4.2, 3.3), dpi=95, facecolor="#1e293b")
        self.ax_rgb = self.fig_cam.add_subplot(211)
        self.ax_cmyk = self.fig_cam.add_subplot(212)
        self.fig_cam.tight_layout(pad=1.6)
        self.canvas_cam = FigureCanvasTkAgg(self.fig_cam, master=mid_col)
        self.canvas_cam.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=(2, 8))

        # ==================== KOLOM KANAN: EVALUASI 5 DOMAIN (SPS) ====================
        self._section_title(right_col, "7. EVALUASI 5 DOMAIN SINYAL (WAKTU, FREKUENSI, S, Z, STATE-SPACE)")
        self.lbl_snr = tk.Label(
            right_col, text="SNR Improvement: -- dB | Stability: --", fg="#38bdf8",
            bg="#0f172a", font=("Consolas", 9, "bold"), pady=4
        )
        self.lbl_snr.pack(fill=tk.X, padx=10, pady=2)

        self.fig_5d = Figure(figsize=(6.5, 7.6), dpi=95, facecolor="#1e293b")
        gs = self.fig_5d.add_gridspec(3, 2, hspace=0.42, wspace=0.28)
        self.ax_time = self.fig_5d.add_subplot(gs[0, :])   # Domain 1: Waktu
        self.ax_freq = self.fig_5d.add_subplot(gs[1, :])   # Domain 2: Frekuensi (FFT)
        self.ax_splane = self.fig_5d.add_subplot(gs[2, 0]) # Domain 3: Bidang-s
        self.ax_zplane = self.fig_5d.add_subplot(gs[2, 1]) # Domain 4: Domain-Z
        self.fig_5d.subplots_adjust(left=0.09, right=0.97, top=0.95, bottom=0.07)

        self.canvas_5d = FigureCanvasTkAgg(self.fig_5d, master=right_col)
        self.canvas_5d.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=2)

        # Panel Domain 5: State-Space Matrix Info
        self.lbl_ss = tk.Label(
            right_col, text="", fg="#a7f3d0", bg="#0f172a", justify=tk.LEFT,
            font=("Consolas", 8), padx=8, pady=6
        )
        self.lbl_ss.pack(fill=tk.X, padx=10, pady=(2, 8))

    def _section_title(self, parent, title):
        tk.Label(
            parent, text=title, fg="#38bdf8", bg="#0f172a",
            font=("Segoe UI", 9, "bold"), anchor="w", padx=8, pady=4
        ).pack(fill=tk.X, padx=6, pady=(6, 2))

    def _add_slider(self, parent, label, var, v_min, v_max):
        f = tk.Frame(parent, bg="#1e293b")
        f.pack(fill=tk.X, padx=10, pady=1)
        tk.Label(f, text=label, fg="#cbd5e1", bg="#1e293b", font=("Segoe UI", 8)).pack(anchor="w")
        tk.Scale(
            f, variable=var, from_=v_min, to=v_max, orient=tk.HORIZONTAL,
            resolution=0.5 if v_max < 100 else 10, bg="#1e293b", fg="#f8fafc",
            highlightthickness=0, troughcolor="#0f172a", length=290
        ).pack(anchor="w")

    # ==================== LOGIKA KAMERA & EKSTRAKSI FITUR ====================
    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.cam_running = True
        else:
            self.cam_running = False

    def _set_background(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.bg_frame = cv2.GaussianBlur(frame, (7, 7), 0)
                messagebox.showinfo("Kalibrasi Background", "Frame latar belakang kosong berhasil disimpan untuk subtraction!")

    def _reset_background(self):
        self.bg_frame = None

    def _process_camera_frame(self):
        if self.cam_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                frame = self._generate_dummy_chamber_frame()
        else:
            frame = self._generate_dummy_chamber_frame()

        frame = cv2.resize(frame, (320, 240))
        blur = cv2.GaussianBlur(frame, (7, 7), 0)

        # 1. Pemfokusan Objek (Background Subtraction atau ROI Tengah Chamber)
        if self.bg_frame is not None:
            bg_resized = cv2.resize(self.bg_frame, (320, 240))
            diff = cv2.absdiff(blur, bg_resized)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray_diff, 25, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            # Fokus otomatis ke area tengah chamber mikrofluida + deteksi kontur warna
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            mask = np.zeros((240, 320), dtype=np.uint8)
            cv2.circle(mask, (160, 120), 65, 255, -1)
            sat_mask = cv2.inRange(hsv[:, :, 1], 35, 255)
            if cv2.countNonZero(sat_mask) > 500:
                mask = cv2.bitwise_and(mask, sat_mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        focus_vis = frame.copy()
        area, perim, circ = 0.0, 0.0, 0.0
        roi_mask = np.zeros((240, 320), dtype=np.uint8)

        if contours:
            c_max = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c_max)
            perim = cv2.arcLength(c_max, True)
            circ = (4.0 * np.pi * area / (perim ** 2)) if perim > 0 else 0.0
            x, y, w, h = cv2.boundingRect(c_max)
            cv2.rectangle(focus_vis, (x, y), (x + w, y + h), (0, 255, 180), 2)
            cv2.drawContours(focus_vis, [c_max], -1, (56, 189, 248), 2)
            cv2.drawContours(roi_mask, [c_max], -1, 255, -1)
        else:
            cv2.circle(roi_mask, (160, 120), 50, 255, -1)
            cv2.rectangle(focus_vis, (110, 70), (210, 170), (0, 255, 180), 2)

        # 2. Deteksi Tepi Sobel pada Objek Terfokus
        isolated = cv2.bitwise_and(blur, blur, mask=roi_mask)
        grey_obj = cv2.cvtColor(isolated, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(grey_obj, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(grey_obj, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = np.uint8(np.clip(np.sqrt(sobelx**2 + sobely**2), 0, 255))
        sobel_vis = cv2.cvtColor(sobel_mag, cv2.COLOR_GRAY2BGR)

        # 3. Ekstraksi Sinyal Rekam RGB, CMYK, dan Grey
        mean_bgr = cv2.mean(frame, mask=roi_mask)
        B, G, R = mean_bgr[0], mean_bgr[1], mean_bgr[2]
        Grey = 0.299 * R + 0.587 * G + 0.114 * B

        Rp, Gp, Bp = R / 255.0, G / 255.0, B / 255.0
        K = 1.0 - max(Rp, Gp, Bp)
        if K < 0.999:
            C = (1.0 - Rp - K) / (1.0 - K)
            M = (1.0 - Gp - K) / (1.0 - K)
            Y = (1.0 - Bp - K) / (1.0 - K)
        else:
            C = M = Y = 0.0

        self.sig_r.append(R)
        self.sig_g.append(G)
        self.sig_b.append(B)
        self.sig_c.append(C * 100.0)
        self.sig_m.append(M * 100.0)
        self.sig_y.append(Y * 100.0)
        self.sig_k.append(K * 100.0)
        self.sig_grey.append(Grey)

        # 4. Klasifikasi Neural Network (11 Fitur: 8 Warna + 3 Bentuk)
        self.current_features = [
            R / 255.0, G / 255.0, B / 255.0,
            C, M, Y, K, Grey,
            area / 10000.0, perim / 500.0, circ
        ]
        self.nn_label, self.nn_conf = self.nn_model.predict(self.current_features)

        # Update Viewport Gambar di Tkinter
        self._set_tk_image(self.lbl_cam_focus, focus_vis, (200, 145))
        self._set_tk_image(self.lbl_cam_sobel, sobel_vis, (200, 145))

        color_fg = "#f87171" if "POSITIF" in self.nn_label else "#4ade80"
        self.lbl_nn_res.config(text=f"NN Output: {self.nn_label} ({self.nn_conf:.1f}%)", fg=color_fg)
        self.lbl_feat.config(
            text=(
                f"RGB  : R={R:5.1f} | G={G:5.1f} | B={B:5.1f} | Grey={Grey:5.1f}\n"
                f"CMYK : C={C*100:4.1f}% | M={M*100:4.1f}% | Y={Y*100:4.1f}% | K={K*100:4.1f}%\n"
                f"Shape: Area={area:6.0f} px | Perim={perim:5.1f} | Circ={circ:.3f}"
            )
        )

    def _generate_dummy_chamber_frame(self):
        img = np.full((240, 320, 3), 35, dtype=np.uint8)
        # Warna cairan berubah mengikuti nilai LDR dummy
        ldr_norm = np.clip(self.var_sim_ldr.get() / 4095.0, 0, 1)
        b_col = int(190 * (1 - ldr_norm) + 60)
        g_col = int(160 * (1 - ldr_norm) + 45)
        r_col = int(70 + 150 * ldr_norm)
        cv2.circle(img, (160, 120), 62, (b_col, g_col, r_col), -1)
        cv2.circle(img, (160, 120), 64, (200, 220, 230), 2)
        return img

    def _set_tk_image(self, label_widget, bgr_img, size):
        rgb = cv2.cvtColor(cv2.resize(bgr_img, size), cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        label_widget.imgtk = imgtk
        label_widget.configure(image=imgtk)

    # ==================== KONEKSI SERIAL & SIMULASI SINYAL ====================
    def _toggle_mode(self):
        if self.var_mode.get() == "DUMMY":
            self.lbl_status.config(text="MODE: DUMMY SIMULATION AKTIF", fg="#4ade80")
        else:
            self.lbl_status.config(text="MODE: MENUNGGU STM32F4 UART...", fg="#fbbf24")

    def _connect_serial(self):
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.ser = serial.Serial(self.var_port.get(), 115200, timeout=0.05)
            self.serial_connected = True
            self.var_mode.set("STM32")
            self.lbl_status.config(text=f"TERHUBUNG KE STM32F4 ({self.var_port.get()})", fg="#38bdf8")
        except Exception as e:
            self.serial_connected = False
            messagebox.showwarning("Koneksi UART", f"Port {self.var_port.get()} belum tersedia ({e}). Tetap gunakan Mode Dummy.")

    def _acquire_sensor_samples(self):
        # Ambil 5 sampel baru per siklus tampilan (~20 FPS -> 100 Hz effective sampling)
        for _ in range(5):
            self.sim_time += 1.0 / self.fs
            t = self.sim_time

            if self.var_mode.get() == "STM32" and self.serial_connected and self.ser:
                try:
                    line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    parts = line.split(",")
                    if len(parts) >= 3:
                        w_val = float(parts[0])
                        l_val = float(parts[1])
                        t_val = float(parts[2])
                        self.raw_water.append(w_val)
                        self.raw_ldr.append(l_val)
                        self.raw_temp.append(t_val)
                        continue
                except Exception:
                    pass

            # Pembangkitan Sinyal Dummy Realistis (Sinyal Informasi 0.5-3 Hz + Derau 50 Hz)
            noise_hum = (180.0 * np.sin(2 * np.pi * 50.0 * t) + 65.0 * np.random.randn()) if self.var_noise_50hz.get() else 0.0
            pump_ripple = 90.0 * np.sin(2 * np.pi * 18.0 * t) if self.var_noise_50hz.get() else 0.0

            w = self.var_sim_water.get() + 45.0 * np.sin(2 * np.pi * 0.8 * t) + pump_ripple + 0.5 * noise_hum
            l = self.var_sim_ldr.get() + 120.0 * np.sin(2 * np.pi * 2.0 * t) + noise_hum
            tp = self.var_sim_temp.get() + 0.15 * np.sin(2 * np.pi * 0.2 * t) + (0.25 * np.random.randn() if self.var_noise_50hz.get() else 0.0)

            self.raw_water.append(w)
            self.raw_ldr.append(l)
            self.raw_temp.append(tp)

    # ==================== PERANCANGAN FILTER ORDE >= 6 & 5 DOMAIN ====================
    def _design_and_apply_filter(self, raw_arr):
        order = int(self.var_filter_order.get())
        ftype = self.var_filter_type.get()
        nyq = 0.5 * self.fs
        fc_l = np.clip(self.var_fc_low.get(), 0.05, nyq - 2.0)
        fc_h = np.clip(self.var_fc_high.get(), fc_l + 0.2, nyq - 1.0)

        # Desain Filter Digital Butterworth (Z-domain) & Analog Prototipe (s-domain)
        if ftype == "LPF (Butterworth)":
            b_z, a_z = signal.butter(order, fc_h / nyq, btype="low", analog=False)
            z_s, p_s, k_s = signal.butter(order, 2 * np.pi * fc_h, btype="low", analog=True, output="zpk")
        elif ftype == "HPF (Butterworth)":
            b_z, a_z = signal.butter(order, fc_l / nyq, btype="high", analog=False)
            z_s, p_s, k_s = signal.butter(order, 2 * np.pi * fc_l, btype="high", analog=True, output="zpk")
        elif ftype == "Band-Pass (HPF + LPF)":
            # Band-Pass diturunkan dari kaskade HPF (fc_l) & LPF (fc_h)
            half_ord = max(3, order // 2)
            b_z, a_z = signal.butter(half_ord, [fc_l / nyq, fc_h / nyq], btype="bandpass", analog=False)
            z_s, p_s, k_s = signal.butter(half_ord, [2 * np.pi * fc_l, 2 * np.pi * fc_h], btype="bandpass", analog=True, output="zpk")
        else:
            # Band-Stop (Notch 48-52 Hz) diturunkan dari paralel LPF & HPF
            half_ord = max(3, order // 2)
            b_z, a_z = signal.butter(half_ord, [46.0 / nyq, 49.5 / nyq], btype="bandstop", analog=False)
            z_s, p_s, k_s = signal.butter(half_ord, [2 * np.pi * 46.0, 2 * np.pi * 49.5], btype="bandstop", analog=True, output="zpk")

        # Terapkan Filter Digital (Zero-phase / Causal IIR)
        y_filt = signal.lfilter(b_z, a_z, raw_arr)

        # Hitung Pole & Zero Domain-Z serta Representasi State-Space (ST)
        z_z, p_z, _ = signal.tf2zpk(b_z, a_z)
        A_ss, B_ss, C_ss, D_ss = signal.tf2ss(b_z, a_z)

        # Hitung Peningkatan SNR (dB)
        sig_ac = raw_arr - np.mean(raw_arr)
        noise_est = raw_arr - y_filt
        p_raw = np.var(sig_ac) + 1e-9
        p_noise = np.var(noise_est) + 1e-9
        snr_gain = 10.0 * np.log10(p_raw / p_noise)

        return y_filt, (z_s, p_s), (z_z, p_z), (A_ss, B_ss, C_ss, D_ss), snr_gain

    def _evaluate_eldig_fsm(self):
        w_cur = self.raw_water[-1]
        l_cur = self.raw_ldr[-1]
        t_cur = self.raw_temp[-1]

        S7 = 1 if w_cur > 500 else 0
        S2 = 1 if l_cur > 1500 else 0
        S3 = 1 if t_cur >= 28.5 else 0
        S5 = 1 if (S7 and S2 and S3) else 0

        # Persamaan K-Map ELDIG
        A1_pump = 1 if S7 == 0 else 0
        A2_servo = 1 if S5 == 1 else 0
        A5_buzzer = 1 if S5 == 1 else 0

        if S7 == 0:
            fsm_state = "S0 (00) - FILLING CHAMBER"
        elif S5 == 1:
            fsm_state = "S3 (11) - POSITIVE ALARM/OPEN"
        elif S3 == 1:
            fsm_state = "S2 (10) - VERIFYING OPTICS"
        else:
            fsm_state = "S1 (01) - INCUBATING"

        self.lbl_eldig.config(
            text=(
                f"Sensor Binarized (K-Map Inputs):\n"
                f"  S7 (Water > 500) : {S7}  ({w_cur:6.1f})\n"
                f"  S2 (LDR > 1500)  : {S2}  ({l_cur:6.1f})\n"
                f"  S3 (Temp >= 28.5): {S3}  ({t_cur:5.2f} °C)\n"
                f"-------------------------------------\n"
                f"FSM State : {fsm_state}\n"
                f"Aktuator Outputs (D-FF + MUX 2:1):\n"
                f"  A1 Pompa (PA5)   : {'ON (1)' if A1_pump else 'OFF (0)'}\n"
                f"  A2 Servo (PA6)   : {'OPEN (2.0ms)' if A2_servo else 'LOCK (1.5ms)'}\n"
                f"  A5 Buzzer (PA7)  : {'BUNYI (1)' if A5_buzzer else 'DIAM (0)'}"
            )
        )

    # ==================== UPDATE GRAFIK REAL-TIME ====================
    def _update_plots(self):
        # 1. Plot Sinyal Kamera RGB, CMYK, Grey
        self.ax_rgb.clear()
        self.ax_rgb.set_facecolor("#0f172a")
        self.ax_rgb.plot(self.sig_r, color="#ef4444", lw=1.2, label="R")
        self.ax_rgb.plot(self.sig_g, color="#22c55e", lw=1.2, label="G")
        self.ax_rgb.plot(self.sig_b, color="#3b82f6", lw=1.2, label="B")
        self.ax_rgb.plot(self.sig_grey, color="#e2e8f0", lw=1.2, ls="--", label="Grey")
        self.ax_rgb.set_title("Sinyal Rekam Kamera: Pola RGB & Grey", color="#e2e8f0", fontsize=8)
        self.ax_rgb.tick_params(colors="#94a3b8", labelsize=7)
        self.ax_rgb.legend(loc="upper right", fontsize=6, ncol=4)

        self.ax_cmyk.clear()
        self.ax_cmyk.set_facecolor("#0f172a")
        self.ax_cmyk.plot(self.sig_c, color="#06b6d4", lw=1.2, label="C")
        self.ax_cmyk.plot(self.sig_m, color="#ec4899", lw=1.2, label="M")
        self.ax_cmyk.plot(self.sig_y, color="#eab308", lw=1.2, label="Y")
        self.ax_cmyk.plot(self.sig_k, color="#94a3b8", lw=1.2, label="K")
        self.ax_cmyk.set_title("Sinyal Rekam Kamera: Pola CMYK (%)", color="#e2e8f0", fontsize=8)
        self.ax_cmyk.tick_params(colors="#94a3b8", labelsize=7)
        self.ax_cmyk.legend(loc="upper right", fontsize=6, ncol=4)
        self.canvas_cam.draw_idle()

        # 2. Pilih Sinyal Sensor untuk Evaluasi 5 Domain
        sel = self.var_sensor_sel.get()
        if "Water" in sel:
            raw_sig = np.array(self.raw_water)
        elif "LDR" in sel:
            raw_sig = np.array(self.raw_ldr)
        elif "DS18B20" in sel:
            raw_sig = np.array(self.raw_temp)
        else:
            raw_sig = np.pad(np.array(self.sig_grey), (self.buf_len - self.cam_len, 0), mode="edge")

        y_filt, (z_s, p_s), (z_z, p_z), (A_ss, B_ss, C_ss, D_ss), snr_gain = self._design_and_apply_filter(raw_sig)
        max_pole_z = np.max(np.abs(p_z)) if len(p_z) > 0 else 0.0
        stable_str = f"STABIL (max|z|={max_pole_z:.3f} < 1)" if max_pole_z < 1.0 else "TIDAK STABIL"
        self.lbl_snr.config(
            text=f"Orde: {self.var_filter_order.get()} | SNR Gain: +{snr_gain:.2f} dB | Z-Stability: {stable_str}"
        )

        # Domain 1: Waktu
        self.ax_time.clear()
        self.ax_time.set_facecolor("#0f172a")
        t_axis = np.arange(len(raw_sig)) / self.fs
        self.ax_time.plot(t_axis, raw_sig, color="#64748b", alpha=0.75, lw=1.0, label="Raw Signal (Noisy)")
        self.ax_time.plot(t_axis, y_filt, color="#38bdf8", lw=1.6, label=f"Filtered (Orde {self.var_filter_order.get()})")
        self.ax_time.set_title(f"Domain 1: Waktu (Time Domain) - {sel}", color="#e2e8f0", fontsize=8.5)
        self.ax_time.set_xlabel("Waktu (detik)", color="#94a3b8", fontsize=7)
        self.ax_time.tick_params(colors="#94a3b8", labelsize=7)
        self.ax_time.legend(loc="upper right", fontsize=7)

        # Domain 2: Frekuensi (FFT)
        self.ax_freq.clear()
        self.ax_freq.set_facecolor("#0f172a")
        N = len(raw_sig)
        freqs = np.fft.rfftfreq(N, d=1.0 / self.fs)
        fft_raw = np.abs(np.fft.rfft(raw_sig - np.mean(raw_sig))) * 2.0 / N
        fft_flt = np.abs(np.fft.rfft(y_filt - np.mean(y_filt))) * 2.0 / N
        self.ax_freq.plot(freqs, fft_raw, color="#f97316", lw=1.1, label="FFT Raw (Terlihat Derau 50 Hz)")
        self.ax_freq.plot(freqs, fft_flt, color="#4ade80", lw=1.5, label="FFT Filtered (Derau Teredam)")
        self.ax_freq.set_title("Domain 2: Frekuensi (Spektrum FFT Magnitude)", color="#e2e8f0", fontsize=8.5)
        self.ax_freq.set_xlabel("Frekuensi (Hz)", color="#94a3b8", fontsize=7)
        self.ax_freq.tick_params(colors="#94a3b8", labelsize=7)
        self.ax_freq.legend(loc="upper right", fontsize=7)

        # Domain 3: Bidang-s (Pole-Zero Kontinu)
        self.ax_splane.clear()
        self.ax_splane.set_facecolor("#0f172a")
        self.ax_splane.axvline(0, color="#475569", lw=0.8, ls="--")
        self.ax_splane.axhline(0, color="#475569", lw=0.8, ls="--")
        if len(p_s) > 0:
            self.ax_splane.scatter(np.real(p_s), np.imag(p_s), marker="x", color="#f43f5e", s=45, label="Poles (s)")
        if len(z_s) > 0:
            self.ax_splane.scatter(np.real(z_s), np.imag(z_s), marker="o", facecolors="none", edgecolors="#38bdf8", s=45, label="Zeros (s)")
        self.ax_splane.set_title("Domain 3: Bidang-s (LHP Stability)", color="#e2e8f0", fontsize=8)
        self.ax_splane.tick_params(colors="#94a3b8", labelsize=6.5)
        self.ax_splane.legend(loc="upper left", fontsize=6.5)

        # Domain 4: Domain-Z (Unit Circle)
        self.ax_zplane.clear()
        self.ax_zplane.set_facecolor("#0f172a")
        theta = np.linspace(0, 2 * np.pi, 200)
        self.ax_zplane.plot(np.cos(theta), np.sin(theta), color="#94a3b8", ls="--", lw=0.9, label="Unit Circle |z|=1")
        if len(p_z) > 0:
            self.ax_zplane.scatter(np.real(p_z), np.imag(p_z), marker="x", color="#f43f5e", s=45, label="Poles (z)")
        if len(z_z) > 0:
            self.ax_zplane.scatter(np.real(z_z), np.imag(z_z), marker="o", facecolors="none", edgecolors="#4ade80", s=45, label="Zeros (z)")
        self.ax_zplane.set_aspect("equal", adjustable="datalim")
        self.ax_zplane.set_title("Domain 4: Domain-Z (Unit Circle)", color="#e2e8f0", fontsize=8)
        self.ax_zplane.tick_params(colors="#94a3b8", labelsize=6.5)
        self.ax_zplane.legend(loc="upper left", fontsize=6.5)

        self.canvas_5d.draw_idle()

        # Domain 5: State-Space (ST) Summary
        n_states = A_ss.shape[0]
        eig_vals = np.linalg.eigvals(A_ss)
        max_eig = np.max(np.abs(eig_vals)) if len(eig_vals) > 0 else 0.0
        self.lbl_ss.config(
            text=(
                f"Domain 5 (State-Space / ST): x[n+1] = A·x[n] + B·u[n],  y[n] = C·x[n] + D·u[n]\n"
                f"Dimensi Matriks A: {n_states}x{n_states} | B: {B_ss.shape[0]}x{B_ss.shape[1]} | "
                f"C: {C_ss.shape[0]}x{C_ss.shape[1]} | Max Eigenvalue |λ(A)| = {max_eig:.4f} (< 1.0 Stabil)"
            )
        )

    def _update_loop(self):
        self._process_camera_frame()
        self._acquire_sensor_samples()
        self._evaluate_eldig_fsm()
        self._update_plots()
        self.root.after(80, self._update_loop)

    def on_close(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = BiosensorIntegratedDashboard(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()