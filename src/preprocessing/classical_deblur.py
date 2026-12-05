
import cv2
import numpy as np
from skimage.restoration import richardson_lucy


def motion_psf(length=9, angle=0):
    """Create normalized linear motion-blur PSF."""
    if length < 3 or length % 2 == 0:
        raise ValueError("length must be odd and >= 3")

    psf = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    radius = (length - 1) / 2

    theta = np.deg2rad(angle)
    dx = radius * np.cos(theta)
    dy = radius * np.sin(theta)

    pt1 = (
        int(round(center - dx)),
        int(round(center - dy)),
    )
    pt2 = (
        int(round(center + dx)),
        int(round(center + dy)),
    )

    cv2.line(psf, pt1, pt2, 1.0, thickness=1)
    psf /= psf.sum()

    return psf


def simulate_blur(image, psf, noise_sigma=2.0, rng=None):
    """Apply synthetic blur and Gaussian noise."""
    if rng is None:
        rng = np.random.default_rng(253)

    blurred = cv2.filter2D(
        image.astype(np.float32),
        ddepth=-1,
        kernel=psf,
        borderType=cv2.BORDER_REFLECT_101,
    )

    if noise_sigma > 0:
        blurred += rng.normal(
            0, noise_sigma, blurred.shape
        ).astype(np.float32)

    return np.clip(blurred, 0, 255).astype(np.uint8)


def psf_to_otf(psf, shape):
    """Convert a centered PSF into an FFT transfer function."""
    kh, kw = psf.shape
    h, w = shape

    kernel = np.zeros((h, w), dtype=np.float32)
    kernel[:kh, :kw] = psf

    kernel = np.roll(
        kernel,
        shift=(-(kh // 2), -(kw // 2)),
        axis=(0, 1),
    )

    return np.fft.fft2(kernel)


def wiener_deblur(image, psf, K=0.01):
    """Regularized inverse filtering with reflect padding."""
    if K <= 0:
        raise ValueError("K must be positive")

    pad = 2 * max(psf.shape)
    src = image.astype(np.float32) / 255.0

    padded = np.pad(
        src,
        ((pad, pad), (pad, pad), (0, 0)),
        mode="reflect",
    )

    H = psf_to_otf(psf, padded.shape[:2])
    W = np.conj(H) / (np.abs(H) ** 2 + K)

    restored = np.empty_like(padded)

    for channel in range(3):
        G = np.fft.fft2(padded[:, :, channel])
        restored[:, :, channel] = np.fft.ifft2(G * W).real

    restored = restored[pad:-pad, pad:-pad]
    return np.clip(restored * 255, 0, 255).astype(np.uint8)


def rl_deblur(image, psf, iterations=15):
    """Richardson-Lucy restoration, per color channel."""
    if iterations < 1:
        raise ValueError("iterations must be positive")

    pad = 2 * max(psf.shape)
    src = image.astype(np.float32) / 255.0

    padded = np.pad(
        src,
        ((pad, pad), (pad, pad), (0, 0)),
        mode="reflect",
    )

    restored = np.empty_like(padded)

    for channel in range(3):
        restored[:, :, channel] = richardson_lucy(
            padded[:, :, channel],
            psf,
            num_iter=iterations,
            clip=False,
        )

    restored = restored[pad:-pad, pad:-pad]
    return np.clip(restored * 255, 0, 255).astype(np.uint8)
