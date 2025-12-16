import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# ======================================================
# UNTUK PEMROSESAN CITRA
# ======================================================

def load_image(path, limit=300):
    """
    Membaca gambar dan mengecilkan ukurannya bila terlalu besar
    untuk mempercepat proses filter manual.
    """
    img = cv2.imread(path)
    if img is None:
        print(f"Tidak dapat membaca file {path}")
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w = img.shape[:2]
    if max(h, w) > limit:
        scale = limit / max(h, w)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        print(f"Resize {path}: {w}x{h} → {resized.shape[1]}x{resized.shape[0]}")
        return resized

    return img


def convert_to_gray(rgb):
    """Mengubah RGB menjadi grayscale menggunakan metode luminansi."""
    R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)
    return gray


def mse(imgA, imgB):
    """Menghitung nilai Mean Squared Error (MSE) antara dua gambar."""
    if imgA.shape != imgB.shape:
        imgB = cv2.resize(imgB, (imgA.shape[1], imgA.shape[0]))

    return np.mean((imgA.astype(float) - imgB.astype(float)) ** 2)


# ======================================================
# NOISE SALT -PEPPER DAN GAUSSIAN
# ======================================================

def apply_salt_pepper(img, ratio):
    """Menyisipkan noise salt-pepper ke gambar."""
    noisy = img.copy()
    rand_map = np.random.rand(*noisy.shape[:2])

    if noisy.ndim == 3:
        noisy[rand_map < ratio / 2] = [255, 255, 255]
        noisy[rand_map > 1 - ratio / 2] = [0, 0, 0]
    else:
        noisy[rand_map < ratio / 2] = 255
        noisy[rand_map > 1 - ratio / 2] = 0

    return noisy


def apply_gaussian(img, mu, sigma):
    """Memberikan noise Gaussian ke setiap piksel."""
    h, w = img.shape[:2]

    if img.ndim == 3:
        gauss = np.random.normal(mu, sigma, (h, w, 3))
    else:
        gauss = np.random.normal(mu, sigma, (h, w))

    return np.clip(img + gauss, 0, 255).astype(np.uint8)


# ======================================================
# FILTER MANUAL
# ======================================================

def manual_filter(img, mode, size=3):
    """
    Menjalankan filter min, max, mean, atau median secara manual.
    """
    pad = size // 2
    h, w = img.shape[:2]

    if img.ndim == 3:
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        result = np.zeros_like(img)
        channels = 3
    else:
        padded = np.pad(img, ((pad, pad), (pad, pad)), mode='edge')[:, :, None]
        result = np.zeros((h, w, 1), dtype=np.uint8)
        channels = 1

    print(f"Mengaplikasikan filter {mode}...")

    for y in range(h):
        for x in range(w):
            for c in range(channels):
                block = padded[y:y+size, x:x+size, c]

                if mode == "min":
                    val = np.min(block)
                elif mode == "max":
                    val = np.max(block)
                elif mode == "mean":
                    val = np.mean(block)
                else:
                    val = np.median(block)

                result[y, x, c] = val

    return result[:, :, 0] if channels == 1 else result


# ======================================================
# MEMBACA GAMBAR
# ======================================================

print("\n--- MEMUAT GAMBAR ---")
land = load_image("gambar-landscape.jpeg")
port = load_image("gambar-portrait.jpeg")

if land is None or port is None:
    raise FileNotFoundError("Gambar tidak ditemukan!")

land_g = convert_to_gray(land)
port_g = convert_to_gray(port)

image_sets = {
    "Original": [
        ("Landscape", land),
        ("Portrait", port),
        ("Landscape Gray", land_g),
        ("Portrait Gray", port_g),
    ]
}

# ======================================================
# PEMBNUATAN NOISE
# ======================================================

print("MEMBUAT VARIASI NOISE")

SP1 = 0.02
SP2 = 0.10
GS1 = 10
GS2 = 40

def create_noise_pack(label, func, *params):
    pack = []
    for name, img in image_sets["Original"]:
        pack.append((name + " + " + label, func(img, *params)))
    return pack

image_sets["SP1"] = create_noise_pack("SP-1", apply_salt_pepper, SP1)
image_sets["SP2"] = create_noise_pack("SP-2", apply_salt_pepper, SP2)
image_sets["GS1"] = create_noise_pack("GS-1", apply_gaussian, 0, GS1)
image_sets["GS2"] = create_noise_pack("GS-2", apply_gaussian, 0, GS2)

# ======================================================
# PENERAPAN FILTERS
# ======================================================

filters = ["min", "max", "median", "mean"]
noise_groups = ["SP1", "SP2", "GS1", "GS2"]

filtered_results = {}

print("\n--- PROSES FILTER MANUAL ---\n")

for ng in noise_groups:
    filtered_results[ng] = {}

    for f in filters:
        group_out = []

        for name, noisy in image_sets[ng]:
            print(f"== {f.upper()} untuk {name} ==")

            filtered = manual_filter(noisy, f)

            if "Landscape Gray" in name:
                ori = land_g
            elif "Portrait Gray" in name:
                ori = port_g
            elif "Landscape" in name:
                ori = land
            else:
                ori = port

            score = mse(ori, filtered)
            group_out.append((f"{name} + {f} (MSE={score:.2f})", filtered))

        filtered_results[ng][f] = group_out


# ======================================================
#  HASIL
# ======================================================

def show_series(data, title):
    """Menampilkan kumpulan gambar sebagai grid."""
    n = len(data)
    cols = 2
    rows = math.ceil(n / cols)

    plt.figure(figsize=(14, rows * 4))
    plt.suptitle(title, fontsize=18, fontweight="bold")

    for i, (label, img) in enumerate(data):
        plt.subplot(rows, cols, i + 1)
        if img.ndim == 2:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(img)
        plt.title(label, fontsize=11)
        plt.xticks([]); plt.yticks([])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# Visualisasi seluruh gambar

show_series(image_sets["Original"], "Gambar Awal")
show_series(image_sets["SP1"], "Noise Salt-Pepper Level 1")
show_series(image_sets["SP2"], "Noise Salt-Pepper Level 2")
show_series(image_sets["GS1"], "Gaussian Noise Level 1")
show_series(image_sets["GS2"], "Gaussian Noise Level 2")

for group in noise_groups:
    for f in filters:
        show_series(
            filtered_results[group][f],
            f"Hasil Filter {f.upper()} pada {group}"
        )

print("\nSelesai — Seluruh gambar telah ditampilkan.")
