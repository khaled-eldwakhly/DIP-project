import numpy as np
from collections import deque


# * ---------- Point operations ----------

def to_gray(img):
    if img.ndim == 2:  # already gray
        return img
    height, width, channels = img.shape
    gray = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            R = int(img[i, j, 0])
            G = int(img[i, j, 1])
            B = int(img[i, j, 2])
            gray[i, j] = int(0.299 * R + 0.587 * G + 0.114 * B)
    return gray


def threshold(img, T=128):
    gray = to_gray(img)
    height, width = gray.shape
    binary = np.zeros((height, width), dtype=np.uint8)
    for i in range(height):
        for j in range(width):
            if gray[i, j] >= T:
                binary[i, j] = 255
            else:
                binary[i, j] = 0
    return binary


def brightness(img, bias):
    result = np.zeros_like(img)
    # ndindex visits every pixel (and every channel if RGB)
    for index in np.ndindex(img.shape):
        new_val = int(img[index]) + bias  # int() prevents uint8 overflow
        if new_val > 255:
            new_val = 255
        elif new_val < 0:
            new_val = 0
        result[index] = new_val
    return result


def brighter(img):
    return brightness(img, 50)


def darker(img):
    return brightness(img, -50)


# * ---------- Contrast and gamma ----------

def contrast_stretching(img):
    if img.ndim == 2:
        img = img[:, :, np.newaxis]  # treat gray as one channel
    stretched = np.zeros_like(img)
    for c in range(img.shape[2]):
        channel = img[:, :, c].astype(np.float32)
        r_min = np.min(channel)
        r_max = np.max(channel)
        if r_max > r_min:
            stretched[:, :, c] = np.clip(
                (channel - r_min) * 255.0 / (r_max - r_min), 0, 255
            ).astype(np.uint8)
        else:
            stretched[:, :, c] = channel.astype(np.uint8)
    return stretched.squeeze()


def histogram_equalization(img):
    gray = to_gray(img)
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min()
    total_pixels = gray.size
    if total_pixels > cdf_min:
        lut = np.round((cdf - cdf_min) * 255.0 / (total_pixels - cdf_min))
        lut = np.clip(lut, 0, 255).astype(np.uint8)
    else:
        lut = np.arange(256, dtype=np.uint8)
    return lut[gray]


def gamma_correction(img, gamma):
    corrected = np.zeros_like(img)
    for index in np.ndindex(img.shape):
        pixel = img[index] / 255.0
        value = pixel ** gamma
        corrected[index] = int(np.clip(value * 255, 0, 255))
    return corrected


def fix_exposure(img):
    # dark image -> gamma < 1, bright image -> gamma > 1
    if np.mean(img) < 128:
        return gamma_correction(img, 0.5)
    return gamma_correction(img, 2.0)


# * ---------- Spatial filters (3x3) ----------

def average_filter(img):
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    m, n, c = img.shape
    mask = np.ones([3, 3]) / 9
    img_new = img.copy()
    for k in range(c):
        for i in range(1, m - 1):
            for j in range(1, n - 1):
                region = img[i-1:i+2, j-1:j+2, k]
                img_new[i, j, k] = int(np.sum(region * mask))
    return img_new.squeeze()


def median_filter(img):
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    m, n, c = img.shape
    img_new = img.copy()
    for k in range(c):
        for i in range(1, m - 1):
            for j in range(1, n - 1):
                temp = [img[i-1, j-1, k], img[i-1, j, k], img[i-1, j+1, k],
                        img[i, j-1, k],   img[i, j, k],   img[i, j+1, k],
                        img[i+1, j-1, k], img[i+1, j, k], img[i+1, j+1, k]]
                temp = sorted(temp)
                img_new[i, j, k] = temp[4]
    return img_new.squeeze()


def convolve(img, kernel):
    rows, cols = img.shape
    output = np.zeros((rows, cols))
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            region = img[i-1:i+2, j-1:j+2]
            output[i, j] = np.sum(region * kernel)
    return output


def normalize(values):
    if values.max() == 0:
        return values.astype(np.uint8)
    return (values / values.max() * 255).astype(np.uint8)


def sobel(img):
    gray = to_gray(img).astype(float)
    Gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gradient_x = convolve(gray, Gx)
    gradient_y = convolve(gray, Gy)
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    return normalize(magnitude)


def laplacian(img):
    gray = to_gray(img).astype(float)
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    return normalize(np.abs(convolve(gray, kernel)))


# * ---------- Frequency filters (FFT) ----------

def apply_mask(gray, mask):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    filtered = fshift * mask
    return np.fft.ifft2(np.fft.ifftshift(filtered))


def to_uint8(values):
    return np.clip(values, 0, 255).astype(np.uint8)


def ideal_mask(rows, cols, R):
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    for u in range(rows):
        for v in range(cols):
            if np.sqrt((u - crow)**2 + (v - ccol)**2) <= R:
                mask[u, v] = 1
    return mask


def gaussian_mask(rows, cols, R):
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.float32)
    for u in range(rows):
        for v in range(cols):
            D = np.sqrt((u - crow)**2 + (v - ccol)**2)
            mask[u, v] = np.exp(-(D**2) / (2 * (R**2)))
    return mask


def butterworth_mask(rows, cols, cutoff, order=2):
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((x - ccol)**2 + (y - crow)**2)
    return 1 / (1 + (distance / cutoff)**(2 * order))


def ideal_low(img):
    gray = to_gray(img)
    mask = ideal_mask(*gray.shape, 50)
    return to_uint8(np.abs(apply_mask(gray, mask)))


def ideal_high(img):
    gray = to_gray(img)
    mask = 1 - ideal_mask(*gray.shape, 50)
    return to_uint8(np.abs(apply_mask(gray, mask)))


def gaussian_low(img):
    gray = to_gray(img)
    mask = gaussian_mask(*gray.shape, 50)
    return to_uint8(np.abs(apply_mask(gray, mask)))


def gaussian_high(img):
    gray = to_gray(img)
    mask = 1 - gaussian_mask(*gray.shape, 50)
    return to_uint8(np.abs(apply_mask(gray, mask)))


def butterworth_low(img):
    gray = to_gray(img)
    mask = butterworth_mask(*gray.shape, cutoff=40)
    return to_uint8(np.abs(apply_mask(gray, mask)))


def sharpen(img):
    gray = to_gray(img).astype(np.float64)
    high_pass = 1 - butterworth_mask(*gray.shape, cutoff=30)
    edges = np.real(apply_mask(gray, high_pass))
    return to_uint8(gray + edges)  # original + edges


# * ---------- Segmentation ----------

def fill_holes(edges):
    rows, cols = edges.shape
    background = np.zeros((rows, cols), dtype=bool)

    # start from the border pixels
    queue = deque()
    for i in range(rows):
        for j in range(cols):
            if i == 0 or j == 0 or i == rows - 1 or j == cols - 1:
                queue.append((i, j))

    # spread through the background until we hit an edge
    while queue:
        i, j = queue.popleft()
        if i < 0 or i >= rows or j < 0 or j >= cols:
            continue
        if background[i, j] or edges[i, j]:
            continue
        background[i, j] = True
        queue.append((i + 1, j))
        queue.append((i - 1, j))
        queue.append((i, j + 1))
        queue.append((i, j - 1))

    return ~background


def edge_segmentation(img):
    gray = to_gray(img) / 255.0
    gaussian = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    Gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    smoothed = convolve(gray, gaussian)
    smoothed = np.pad(smoothed[1:-1, 1:-1], 1, mode="edge")  # fix black border
    gx = convolve(smoothed, Gx)
    gy = convolve(smoothed, Gy)
    edges = np.sqrt(gx**2 + gy**2) > 0.15

    return fill_holes(edges).astype(np.uint8) * 255


def knn_segmentation(img, k=3):
    if img.ndim == 2:
        img = np.dstack([img, img, img])

    X_train = [[255, 0, 0], [250, 10, 10],   # Red
               [0, 255, 0], [10, 250, 10],   # Green
               [0, 0, 255], [10, 10, 250]]   # Blue
    y_train = [0, 0, 1, 1, 2, 2]
    colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]

    height, width, _ = img.shape
    segmented = np.zeros_like(img)

    for i in range(height):
        for j in range(width):
            R, G, B = int(img[i, j, 0]), int(img[i, j, 1]), int(img[i, j, 2])

            distances = []
            for (r, g, b), label in zip(X_train, y_train):
                d = (R - r)**2 + (G - g)**2 + (B - b)**2
                distances.append((d, label))
            distances.sort()

            votes = [0, 0, 0]
            for d, label in distances[:k]:
                votes[label] += 1

            segmented[i, j] = colors[votes.index(max(votes))]

    return segmented