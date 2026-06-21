import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
import time
# ================================
# 1. LOAD IMAGE
# ================================
img = cv2.imread('gambar.jpeg', 0)
if img is None:
    raise Exception("Gambar tidak ditemukan!")

# ================================
# 2. NOISE PERIODIK
# ================================
rows, cols = img.shape
x = np.arange(cols)
y = np.arange(rows)
X, Y = np.meshgrid(x, y)

noise = 50 * np.sin(2 * np.pi * X / 30)
img_noise = np.clip(img + noise, 0, 255).astype(np.uint8)

# ================================
# 3. FFT
# ================================
f = np.fft.fft2(img_noise)
fshift = np.fft.fftshift(f)
magnitude = np.log(np.abs(fshift) + 1)
phase = np.angle(fshift)

# ================================
# IDENTIFIKASI FREKUENSI DOMINAN
# ================================
threshold = np.percentile(magnitude, 99)
points = np.where(magnitude > threshold)

# ================================
# REKONSTRUKSI
# ================================
recon_mag = np.abs(np.fft.ifft2(np.fft.ifftshift(np.abs(fshift))))
recon_phase = np.abs(np.fft.ifft2(np.exp(1j * phase)))

# ================================
# FILTERING
# ================================
def ideal_lowpass(fshift, cutoff):
    rows, cols = fshift.shape
    crow, ccol = rows//2, cols//2
    mask = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            if (i-crow)**2 + (j-ccol)**2 <= cutoff**2:
                mask[i,j] = 1
    return fshift * mask

def ideal_highpass(fshift, cutoff):
    return fshift - ideal_lowpass(fshift, cutoff)

def gaussian_lowpass(fshift, sigma):
    rows, cols = fshift.shape
    x = np.linspace(-cols//2, cols//2, cols)
    y = np.linspace(-rows//2, rows//2, rows)
    X, Y = np.meshgrid(x, y)
    gaussian = np.exp(-(X**2 + Y**2)/(2*sigma**2))
    return fshift * gaussian

def gaussian_highpass(fshift, sigma):
    return fshift - gaussian_lowpass(fshift, sigma)

def notch_filter(fshift):
    mag = np.log(np.abs(fshift) + 1)
    mask = np.ones_like(fshift)

    threshold = np.percentile(mag, 99)
    points = np.where(mag > threshold)

    rows, cols = fshift.shape

    for i, j in zip(points[0], points[1]):
        if abs(i - rows//2) > 10 and abs(j - cols//2) > 10:
            mask[i-3:i+3, j-3:j+3] = 0

    return fshift * mask

def reconstruct(fshift):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(fshift)))

# APPLY FILTER
ideal_lpf = reconstruct(ideal_lowpass(fshift, 30))
ideal_hpf = reconstruct(ideal_highpass(fshift, 30))

gauss_lpf = reconstruct(gaussian_lowpass(fshift, 30))
gauss_hpf = reconstruct(gaussian_highpass(fshift, 30))

notch = reconstruct(notch_filter(fshift))

# ================================
# 4. WAVELET
# ================================
coeffs = pywt.wavedec2(img_noise, 'db4', level=2)
cA2, (cH2, cV2, cD2), _ = coeffs

coeffs_new = [cA2, (None,None,None), (None,None,None)]
wavelet_recon = pywt.waverec2(coeffs_new, 'db4')
wavelet_recon = wavelet_recon[:img.shape[0], :img.shape[1]]

# ================================
# ====== PLOT 1 ======
# ================================
plt.figure(figsize=(8,4))
plt.suptitle("Perbandingan Citra Asli dan Noise Periodik", fontsize=14)

plt.subplot(1,2,1)
plt.imshow(img, cmap='gray')
plt.title('Citra Asli')
plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(img_noise, cmap='gray')
plt.title('Citra dengan Noise Periodik')
plt.axis('off')

plt.tight_layout()
plt.show()

# ================================
# ====== PLOT 2 ======
# ================================
plt.figure(figsize=(12,6))
plt.suptitle("Analisis FFT, Rekonstruksi, dan Filtering", fontsize=14)
plt.subplot(2,4,1)
plt.imshow(magnitude, cmap='gray')
plt.title('Magnitude Spectrum')

plt.subplot(2,4,2)
plt.imshow(phase, cmap='gray')
plt.title('Phase Spectrum')

plt.subplot(2,4,3)
plt.imshow(magnitude, cmap='gray')
plt.scatter(points[1], points[0], color='red', s=5)
plt.title('Frekuensi Dominan')

plt.subplot(2,4,4)
plt.imshow(recon_phase, cmap='gray')
plt.title('Rekonstruksi Phase')

plt.subplot(2,4,5)
plt.imshow(recon_mag, cmap='gray')
plt.title('Rekonstruksi Magnitude')

plt.subplot(2,4,6)
plt.imshow(ideal_lpf, cmap='gray')
plt.title('Ideal Lowpass')

plt.subplot(2,4,7)
plt.imshow(gauss_lpf, cmap='gray')
plt.title('Gaussian Lowpass')

plt.subplot(2,4,8)
plt.imshow(notch, cmap='gray')
plt.title('Notch Filter')

plt.tight_layout()
plt.show()

# ================================
# ====== PLOT 3 ======
# ================================
plt.figure(figsize=(12,6))
plt.suptitle("Transformasi Wavelet dan Highpass Filtering", fontsize=14)

plt.subplot(2,4,1)
plt.imshow(cA2, cmap='gray')
plt.title('Approximation (cA2)')

plt.subplot(2,4,2)
plt.imshow(cH2, cmap='gray')
plt.title('Horizontal Detail')

plt.subplot(2,4,3)
plt.imshow(cV2, cmap='gray')
plt.title('Vertical Detail')

plt.subplot(2,4,4)
plt.imshow(cD2, cmap='gray')
plt.title('Diagonal Detail')

plt.subplot(2,4,5)
plt.imshow(wavelet_recon, cmap='gray')
plt.title('Rekonstruksi Wavelet')

plt.subplot(2,4,6)
plt.imshow(ideal_hpf, cmap='gray')
plt.title('Ideal Highpass')

plt.subplot(2,4,7)
plt.imshow(gauss_hpf, cmap='gray')
plt.title('Gaussian Highpass')

plt.subplot(2,4,8)
plt.imshow(notch, cmap='gray')
plt.title('Hasil Terbaik (Notch)')

plt.tight_layout()
plt.show()

# ================================
# FUNGSI METRIK
# ================================
def mse(original, processed):
    return np.mean((original.astype(np.float64) - processed.astype(np.float64))**2)

def psnr(original, processed):
    mse_val = mse(original, processed)
    if mse_val == 0:
        return 100
    return 10 * np.log10(255**2 / mse_val)

# ================================
# HITUNG WAKTU + PSNR
# ================================
results = []

start = time.time()
ideal_lpf = reconstruct(ideal_lowpass(fshift, 30))
t_ideal = time.time() - start
results.append(["Ideal LPF", psnr(img, ideal_lpf), t_ideal])

start = time.time()
gauss_lpf = reconstruct(gaussian_lowpass(fshift, 30))
t_gauss = time.time() - start
results.append(["Gaussian LPF", psnr(img, gauss_lpf), t_gauss])

start = time.time()
notch = reconstruct(notch_filter(fshift))
t_notch = time.time() - start
results.append(["Notch Filter", psnr(img, notch), t_notch])

start = time.time()
coeffs = pywt.wavedec2(img_noise, 'db4', level=2)
cA2, (cH2, cV2, cD2), _ = coeffs
coeffs_new = [cA2, (None,None,None), (None,None,None)]
wavelet_recon = pywt.waverec2(coeffs_new, 'db4')
wavelet_recon = wavelet_recon[:img.shape[0], :img.shape[1]]
t_wavelet = time.time() - start
results.append(["Wavelet", psnr(img, wavelet_recon), t_wavelet])

# ================================
# TAMPILKAN TABEL
# ================================
print("\n===== PERBANDINGAN METRIK =====")
print("{:<15} {:<15} {:<15}".format("Metode", "PSNR (dB)", "Waktu (s)"))

for r in results:
    print("{:<15} {:<15.2f} {:<15.4f}".format(r[0], r[1], r[2]))