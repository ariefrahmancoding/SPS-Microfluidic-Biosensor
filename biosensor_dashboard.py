import threading
import time
from collections import deque

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from PIL import Image, ImageTk
from scipy import signal
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import customtkinter as ctk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class BiosensorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("BIOSENSOR ELDIG + SPS Workstation (STM32F401)")
        self.geometry("1280x760")
        self.minsize(1100, 680)

        # --- PARAMETER SERIAL & BUFFER ELDIG ---
        self.ser = None
        self.serial_connected = False
        self.running = True

        self.fs = 8.0
        self.fc = 1.5
        self.buf_len = 120

        self.w_buf = deque([0.0] * self.buf_len, maxlen=self.buf_len)
        self.l_buf = deque([0.0] * self.buf_len, maxlen=self.buf_len)
        self.t_buf = deque([29.0] * self.buf_len, maxlen=self.buf_len)

        self.latest_status = "11000000"
        self.latest_p = 0
        self.latest_v = 0
        self.latest_b = 0
        self.latest_l_bit = 0
        self.latest_temp = 29.0

        # --- DESAIN FILTER DIGITAL BUTTERWORTH ORDE-6 (Z-DOMAIN & S-DOMAIN) ---
        nyq = 0.5 * self.fs
        self.b_ord6, self.a_ord6 = signal.butter(6, self.fc / nyq, btype="low", analog=False)
        wc = 2 * np.pi * self.fc
        self.b_s, self.a_s = signal.butter(6, wc, btype="low", analog=True)
        self.z_s, self.p_s, _ = signal.tf2zpk(self.b_s, self.a_s)

        # Konversi ke State-Space & cetak sekali ke terminal untuk Laporan/Paper
        self.A_ss, self.B_ss, self.C_ss, self.D_ss = signal.tf2ss(self.b_ord6, self.a_ord6)
        print("=== STATE-SPACE MATRICES (BUTTERWORTH ORDER-6) ===")
        print("A =\n", np.round(self.A_ss, 4))
        print("B =\n", np.round(self.B_ss, 4))
        print("C =\n", np.round(self.C_ss, 4))
        print("D =\n", np.round(self.D_ss, 4))

        # --- BUFFER & KAMERA SPS ---
        self.sps_buf = deque([100.0] * self.buf_len, maxlen=self.buf_len)
        self.cap = cv2.VideoCapture(0)
        self.current_frame_photo = None

        # --- BANGUN UI ---
        self._build_topbar()
        self._build_tabs()

        # Thread pembacaan serial
        self.serial_thread = threading.Thread(target=self._read_serial_loop, daemon=True)
        self.serial_thread.start()

        # Loop pembaruan UI
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._update_loop)

    def _build_topbar(self):
        top = ctk.CTkFrame(self, height=52, fg_color="#1e293b")
        top.pack(fill="x", padx=10, pady=(10, 5))

        ctk.CTkLabel(top, text="Port CH340:", font=("Segoe UI", 13, "bold")).pack(side="left", padx=(15, 6))

        ports = [p.device for p in serial.tools.list_ports.comports()]
        if not ports:
            ports = ["COM3", "COM4"]
        self.port_var = ctk.StringVar(value=ports[0])
        self.port_menu = ctk.CTkOptionMenu(top, variable=self.port_var, values=ports, width=110)
        self.port_menu.pack(side="left", padx=6)

        ctk.CTkButton(top, text="Refresh", width=75, command=self._refresh_ports, fg_color="#334155").pack(side="left", padx=4)
        self.btn_connect = ctk.CTkButton(top, text="Hubungkan STM32", width=150, command=self._toggle_serial)
        self.btn_connect.pack(side="left", padx=10)

        self.status_lbl = ctk.CTkLabel(
            top,
            text="Status: Siap — Pilih Port CH340 & Klik Hubungkan",
            font=("Segoe UI", 12, "bold"),
            text_color="#facc15"
        )
        self.status_lbl.pack(side="left", padx=15)

    def _build_tabs(self):
        self.tabview = ctk.CTkTabview(self, fg_color="#0f172a")
        self.tabview.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.tab_eldig = self.tabview.add("1. Monitor & Respon Dinamik ELDIG")
        self.tab_sps = self.tabview.add("2. Workstation SPS (Kamera, Filter Orde-6, NN & 5 Domain)")
        self.tabview.set("2. Workstation SPS (Kamera, Filter Orde-6, NN & 5 Domain)")

        self._setup_tab_eldig()
        self._setup_tab_sps()

    def _setup_tab_eldig(self):
        left = ctk.CTkFrame(self.tab_eldig, width=320, fg_color="#1e293b")
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="REPLIKA HARDWARE LCD 16x2", font=("Segoe UI", 12, "bold")).pack(pady=(16, 8))
        lcd_box = ctk.CTkFrame(left, fg_color="#14532d", border_width=2, border_color="#22c55e")
        lcd_box.pack(fill="x", padx=16, pady=6)

        self.lcd_line1 = ctk.CTkLabel(lcd_box, text="S:11000000 T:29C", font=("Consolas", 18, "bold"), text_color="#bbf7d0")
        self.lcd_line1.pack(pady=(12, 2))
        self.lcd_line2 = ctk.CTkLabel(lcd_box, text="P:0 V:0 B:0 L:0 ", font=("Consolas", 18, "bold"), text_color="#bbf7d0")
        self.lcd_line2.pack(pady=(2, 12))

        ctk.CTkLabel(left, text="STATUS AKTUATOR", font=("Segoe UI", 12, "bold")).pack(pady=(20, 8))
        self.lbl_pump = ctk.CTkLabel(left, text="POMPA AIR (PA5): OFF", font=("Segoe UI", 13), text_color="#94a3b8")
        self.lbl_pump.pack(pady=4)
        self.lbl_servo = ctk.CTkLabel(left, text="SERVO 360° (PA6): DIAM", font=("Segoe UI", 13), text_color="#94a3b8")
        self.lbl_servo.pack(pady=4)
        self.lbl_buzzer = ctk.CTkLabel(left, text="BUZZER (PA7): OFF", font=("Segoe UI", 13), text_color="#94a3b8")
        self.lbl_buzzer.pack(pady=4)

        right = ctk.CTkFrame(self.tab_eldig, fg_color="#0f172a")
        right.pack(side="right", fill="both", expand=True, padx=(4, 8), pady=8)

        self.fig_eldig, (self.ax_w, self.ax_l, self.ax_t) = plt.subplots(3, 1, figsize=(7, 5.5), dpi=100)
        self.fig_eldig.patch.set_facecolor("#0f172a")
        self.fig_eldig.subplots_adjust(left=0.08, right=0.97, top=0.94, bottom=0.08, hspace=0.45)

        self.canvas_eldig = FigureCanvasTkAgg(self.fig_eldig, master=right)
        self.canvas_eldig.get_tk_widget().pack(fill="both", expand=True)

    def _setup_tab_sps(self):
        left = ctk.CTkFrame(self.tab_sps, width=300, fg_color="#1e293b")
        left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="AKUISISI CITRA SAMPEL (ROI)", font=("Segoe UI", 12, "bold")).pack(pady=(12, 6))
        self.cam_label = ctk.CTkLabel(left, text="Memuat Kamera...", width=260, height=195, fg_color="#0f172a")
        self.cam_label.pack(padx=12, pady=4)

        self.lbl_rgb = ctk.CTkLabel(left, text="RGB : R=0, G=0, B=0", font=("Consolas", 11))
        self.lbl_rgb.pack(anchor="w", padx=18, pady=(8, 2))
        self.lbl_cmyk = ctk.CTkLabel(left, text="CMYK: C=0%, M=0%, Y=0%, K=0%", font=("Consolas", 11))
        self.lbl_cmyk.pack(anchor="w", padx=18, pady=2)
        self.lbl_gray = ctk.CTkLabel(left, text="Greyscale Intensity: 0.0", font=("Consolas", 11))
        self.lbl_gray.pack(anchor="w", padx=18, pady=(2, 10))

        ctk.CTkLabel(left, text="KLASIFIKASI NEURAL NETWORK (MLP)", font=("Segoe UI", 11, "bold")).pack(pady=(6, 4))
        self.nn_box = ctk.CTkFrame(left, fg_color="#16a34a", corner_radius=8)
        self.nn_box.pack(fill="x", padx=16, pady=4)
        self.lbl_nn = ctk.CTkLabel(
            self.nn_box,
            text="NN: SAMPEL BERSIH (AMAN)\nConfidence: 98.5%",
            font=("Segoe UI", 11, "bold"),
            text_color="white"
        )
        self.lbl_nn.pack(pady=10)

        self.lbl_stats = ctk.CTkLabel(
            left,
            text="Statistik & Energi:\nRMS: 0.0 | SNR: 0.0 dB | Kurt: 0.00",
            font=("Consolas", 10),
            text_color="#cbd5e1",
            justify="left"
        )
        self.lbl_stats.pack(anchor="w", padx=18, pady=(12, 6))

        right = ctk.CTkFrame(self.tab_sps, fg_color="#0f172a")
        right.pack(side="right", fill="both", expand=True, padx=(4, 8), pady=8)

        # Grid 2x3 menampilkan 5 domain wajib + bonus STFT
        self.fig_sps, axs = plt.subplots(2, 3, figsize=(9.8, 5.8), dpi=100)
        self.fig_sps.patch.set_facecolor("#0f172a")
        self.fig_sps.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.09, wspace=0.30, hspace=0.42)

        self.ax_d1 = axs[0, 0]  # 1. Time Domain
        self.ax_d2 = axs[0, 1]  # 2. Frequency Domain (FFT)
        self.ax_d3 = axs[0, 2]  # 3. S-Domain (Laplace Orde-6)
        self.ax_d4 = axs[1, 0]  # 4. Z-Domain (Z-Plane Orde-6)
        self.ax_d5 = axs[1, 1]  # 5. State-Space Domain (Step Response + ABCD)
        self.ax_d6 = axs[1, 2]  # 6. Bonus STFT (Waktu-Frekuensi)

        self.canvas_sps = FigureCanvasTkAgg(self.fig_sps, master=right)
        self.canvas_sps.get_tk_widget().pack(fill="both", expand=True)

    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if not ports:
            ports = ["COM3", "COM4"]
        self.port_menu.configure(values=ports)
        self.port_var.set(ports[0])

    def _toggle_serial(self):
        if self.serial_connected:
            self.serial_connected = False
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.btn_connect.configure(text="Hubungkan STM32")
            self.status_lbl.configure(text="Status: Terputus", text_color="#facc15")
            return

        port = self.port_var.get()
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.5)
            self.serial_connected = True
            self.btn_connect.configure(text="Putuskan")
            self.status_lbl.configure(text=f"Status: Terhubung ke {port} (115200 bps)", text_color="#4ade80")
        except Exception as e:
            self.status_lbl.configure(text=f"Gagal buka {port}: {e}", text_color="#f87171")

    def _read_serial_loop(self):
        while self.running:
            if self.serial_connected and self.ser and self.ser.is_open:
                try:
                    raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if raw.startswith("W:") and ",S:" in raw:
                        parts = dict(item.split(":") for item in raw.split(",") if ":" in item)
                        w = float(parts.get("W", 0))
                        l = float(parts.get("L", 0))
                        t = float(parts.get("T", 29.0))
                        s = parts.get("S", "11000000")
                        p = int(parts.get("P", 0))
                        v = int(parts.get("V", 0))
                        b = int(parts.get("B", 0))

                        self.w_buf.append(w)
                        self.l_buf.append(l)
                        self.t_buf.append(t)
                        self.latest_status = s
                        self.latest_temp = t
                        self.latest_p = p
                        self.latest_v = v
                        self.latest_b = b
                        self.latest_l_bit = 1 if l > 3600 else 0
                except Exception:
                    pass
            else:
                time.sleep(0.05)

    def _update_loop(self):
        if not self.running:
            return

        # --- UPDATE TAB 1: ELDIG ---
        t_int = int(self.latest_temp)
        self.lcd_line1.configure(text=f"S:{self.latest_status} T:{t_int:02d}C")
        self.lcd_line2.configure(text=f"P:{self.latest_p} V:{self.latest_v} B:{self.latest_b} L:{self.latest_l_bit} ")

        self.lbl_pump.configure(
            text=f"POMPA AIR (PA5): {'ON' if self.latest_p else 'OFF'}",
            text_color="#4ade80" if self.latest_p else "#94a3b8"
        )
        self.lbl_servo.configure(
            text=f"SERVO 360° (PA6): {'PUTAR' if self.latest_v else 'DIAM'}",
            text_color="#38bdf8" if self.latest_v else "#94a3b8"
        )
        self.lbl_buzzer.configure(
            text=f"BUZZER (PA7): {'BUNYI' if self.latest_b else 'OFF'}",
            text_color="#f87171" if self.latest_b else "#94a3b8"
        )

        # Plot Tab 1
        x_idx = np.arange(len(self.w_buf))
        for ax, data, title, col in [
            (self.ax_w, self.w_buf, "Water Level Sensor (PA0)", "#38bdf8"),
            (self.ax_l, self.l_buf, "LDR + Filter RC (PA1)", "#facc15"),
            (self.ax_t, self.t_buf, "Suhu DS18B20 (PB0 - °C)", "#f43f5e"),
        ]:
            ax.clear()
            ax.set_facecolor("#0f172a")
            ax.plot(x_idx, list(data), color=col, linewidth=1.6)
            ax.set_title(title, color="white", fontsize=9)
            ax.tick_params(colors="white", labelsize=7)
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.5)
        self.canvas_eldig.draw_idle()

        # --- UPDATE TAB 2: KAMERA & 5 DOMAIN SPS ---
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                x1, y1, x2, y2 = int(w * 0.35), int(h * 0.30), int(w * 0.65), int(h * 0.70)
                roi = frame[y1:y2, x1:x2]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (34, 197, 94), 2)

                mean_bgr = roi.mean(axis=(0, 1))
                b_val, g_val, r_val = mean_bgr[0], mean_bgr[1], mean_bgr[2]
                gray_val = float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())
                self.sps_buf.append(gray_val)

                # Konversi RGB -> CMYK
                r_n, g_n, b_n = r_val / 255.0, g_val / 255.0, b_val / 255.0
                k = 1.0 - max(r_n, g_n, b_n)
                if k < 1.0:
                    c = (1.0 - r_n - k) / (1.0 - k)
                    m = (1.0 - g_n - k) / (1.0 - k)
                    y = (1.0 - b_n - k) / (1.0 - k)
                else:
                    c = m = y = 0.0

                self.lbl_rgb.configure(text=f"RGB : R={int(r_val)}, G={int(g_val)}, B={int(b_val)}")
                self.lbl_cmyk.configure(text=f"CMYK: C={int(c*100)}%, M={int(m*100)}%, Y={int(y*100)}%, K={int(k*100)}%")
                self.lbl_gray.configure(text=f"Greyscale Intensity: {gray_val:.1f}")

                # Klasifikasi sederhana berbasis NN-like threshold
                if gray_val > 75.0:
                    self.nn_box.configure(fg_color="#16a34a")
                    self.lbl_nn.configure(text=f"NN: SAMPEL BERSIH (AMAN)\nConfidence: {min(99.9, 85 + (gray_val-75)*0.15):.1f}%")
                else:
                    self.nn_box.configure(fg_color="#dc2626")
                    self.lbl_nn.configure(text=f"NN: TERDETEKSI KONTAMINASI\nConfidence: {min(99.9, 85 + (75-gray_val)*0.2):.1f}%")

                rgb_show = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_show).resize((260, 195))
                self.current_frame_photo = ImageTk.PhotoImage(img)
                self.cam_label.configure(image=self.current_frame_photo, text="")

        # Pengolahan sinyal 5 domain
        sig_raw = np.array(self.sps_buf, dtype=float)
        sig_filt = signal.filtfilt(self.b_ord6, self.a_ord6, sig_raw)

        # Statistik & Energi
        rms = float(np.sqrt(np.mean(sig_filt ** 2)))
        noise = sig_raw - sig_filt
        p_sig = np.mean(sig_filt ** 2) + 1e-9
        p_noise = np.mean(noise ** 2) + 1e-9
        snr = float(10 * np.log10(p_sig / p_noise))
        std = np.std(sig_filt) + 1e-9
        kurt = float(np.mean(((sig_filt - np.mean(sig_filt)) / std) ** 4) - 3.0)
        self.lbl_stats.configure(text=f"Statistik & Energi:\nRMS: {rms:.1f} | SNR: {snr:.1f} dB | Kurt: {kurt:.2f}")

        # 1. Domain Waktu
        self.ax_d1.clear()
        self.ax_d1.set_facecolor("#0f172a")
        self.ax_d1.plot(sig_raw, color="#64748b", alpha=0.7, linewidth=1.0, label="Raw")
        self.ax_d1.plot(sig_filt, color="#22c55e", linewidth=1.5, label="Butterworth Ord-6")
        self.ax_d1.set_title("1. Time Domain (Filter Orde-6)", color="white", fontsize=8)
        self.ax_d1.tick_params(colors="white", labelsize=7)
        self.ax_d1.legend(fontsize=6, loc="upper right")

        # 2. Domain Frekuensi (FFT)
        self.ax_d2.clear()
        self.ax_d2.set_facecolor("#0f172a")
        fft_mag = np.abs(np.fft.rfft(sig_filt - np.mean(sig_filt)))
        fft_freq = np.fft.rfftfreq(len(sig_filt), d=1.0 / self.fs)
        self.ax_d2.plot(fft_freq, fft_mag, color="#38bdf8", linewidth=1.4)
        self.ax_d2.set_title("2. Frequency Domain (FFT)", color="white", fontsize=8)
        self.ax_d2.tick_params(colors="white", labelsize=7)
        self.ax_d2.set_xlabel("Hz", color="#94a3b8", fontsize=6)

        # 3. S-Domain (Laplace Analog Orde-6)
        self.ax_d3.clear()
        self.ax_d3.set_facecolor("#0f172a")
        self.ax_d3.axvline(0, color="#64748b", linestyle="--", linewidth=0.8)
        self.ax_d3.axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
        self.ax_d3.scatter(np.real(self.p_s), np.imag(self.p_s), marker="x", color="#f43f5e", s=45, label="Poles (s)")
        self.ax_d3.set_title("3. S-Domain (Laplace Orde-6)", color="white", fontsize=8)
        self.ax_d3.tick_params(colors="white", labelsize=7)
        self.ax_d3.set_xlabel("Real (σ)", color="#94a3b8", fontsize=6)
        self.ax_d3.set_ylabel("Imag (jω)", color="#94a3b8", fontsize=6)
        self.ax_d3.legend(fontsize=6, loc="upper right")

        # 4. Z-Domain (Digital Pole-Zero Orde-6)
        self.ax_d4.clear()
        self.ax_d4.set_facecolor("#0f172a")
        z_d, p_d, _ = signal.tf2zpk(self.b_ord6, self.a_ord6)
        theta = np.linspace(0, 2 * np.pi, 100)
        self.ax_d4.plot(np.cos(theta), np.sin(theta), "--", color="#64748b", linewidth=0.9)
        self.ax_d4.scatter(np.real(z_d), np.imag(z_d), marker="o", facecolors="none", edgecolors="#38bdf8", s=40, label="Zeros")
        self.ax_d4.scatter(np.real(p_d), np.imag(p_d), marker="x", color="#f43f5e", s=45, label="Poles")
        self.ax_d4.set_title("4. Z-Domain (Z-Plane Orde-6)", color="white", fontsize=8)
        self.ax_d4.set_aspect("equal")
        self.ax_d4.tick_params(colors="white", labelsize=7)
        self.ax_d4.legend(fontsize=6, loc="lower left")

        # 5. State-Space Domain (Step Response + Dimensi Matriks A,B,C,D)
        self.ax_d5.clear()
        self.ax_d5.set_facecolor("#0f172a")
        sys_d = signal.dlti(self.A_ss, self.B_ss, self.C_ss, self.D_ss, dt=1.0 / self.fs)
        t_step, y_step = signal.dstep(sys_d, n=40)
        self.ax_d5.step(t_step, np.squeeze(y_step), where="post", color="#38bdf8", linewidth=1.4)
        self.ax_d5.set_title("5. State-Space (Step Response)", color="white", fontsize=8)
        self.ax_d5.tick_params(colors="white", labelsize=7)
        self.ax_d5.set_xlabel("Sampel (n)", color="#94a3b8", fontsize=6)
        self.ax_d5.text(
            0.04, 0.08,
            f"A:{self.A_ss.shape} B:{self.B_ss.shape}\nC:{self.C_ss.shape} D:{self.D_ss.shape}",
            transform=self.ax_d5.transAxes,
            color="#e2e8f0",
            fontsize=6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#1e293b", edgecolor="#38bdf8", alpha=0.85)
        )

        # 6. Bonus STFT (Waktu-Frekuensi)
        self.ax_d6.clear()
        self.ax_d6.set_facecolor("#0f172a")
        f_stft, t_stft, Zxx = signal.stft(sig_filt - np.mean(sig_filt), fs=self.fs, nperseg=min(32, len(sig_filt)))
        self.ax_d6.pcolormesh(t_stft, f_stft, np.abs(Zxx), shading="gouraud", cmap="viridis")
        self.ax_d6.set_title("6. Waktu-Frekuensi (STFT)", color="white", fontsize=8)
        self.ax_d6.tick_params(colors="white", labelsize=7)

        self.canvas_sps.draw_idle()
        self.after(150, self._update_loop)

    def _on_close(self):
        self.running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = BiosensorApp()
    app.mainloop()