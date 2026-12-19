# SPS-Microfluidic-Biosensor
Kebutuhan akses untuk project tugas SPS
Three-Stage Filtered Microfluidic Biosensor and RGB/CMYK-Sobel Vision System
Sistem biosensor mikrofluida portabel berbasis STM32F401RCT6 dan aplikasi lintas platform .NET MAUI untuk skrining patogen point-of-care.

Tim Pengembang & Afiliasi
- Pembimbing : Ir. Dwi Oktavianto Wahyu Nugroho, S.T., M.T.
- Anggota: Arief Rahman (NRP 2042251034)
- Institusi: Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS)

Tautan Terkait
- Skematik Rangkaian (Cirkit Designer):** https://app.cirkitdesigner.com/project/7092e032-3a05-40d5-91ff-28e2706c4c06
- 
Spesifikasi Ringkas
- Tahap 1 (Analog): Filter RC anti-aliasing (R = 10 kΩ, C = 1 µF, fc = 15,92 Hz) pada kanal S1 (PA0) dan S2 (PA1).
- Tahap 2 (Digital, STM32F401RCT6): STIM2 ISR deterministik 100 Hz, 3 seksi biquad SOS Butterworth orde 6 (LPF 3,0 Hz, BPF 0,5–5,0 Hz, LPF 2,0 Hz), kendali pompa peristaltik (PA5), servo SG90 (PA6), buzzer (PA7), dan telemetri 10 kolom CSV via USART1 115200 bps.
- Tahap 3 (Visi Komputer, .NET MAUI):** Pemrosesan off-UI-thread 5 Hz (`Task.Run()`), background subtraction (`mean(|I - B|) > 25`), konversi RGB/CMYK/greyscale, smoothing 3×3, dan deteksi tepi Sobel (`G > 45`).

Status Hak Kekayaan Intelektual
Copyright (c) 2026 Institut Teknologi Sepuluh Nopember (ITS). All Rights Reserved.
Didaftarkan melalui Kantor Transfer Teknologi (TTO) — DIKST ITS.
