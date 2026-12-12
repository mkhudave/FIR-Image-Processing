
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, util


def load_image():
    """Load a sample grayscale image."""
    image = data.camera()
    image = image.astype(np.float64) / 255.0
    return image


def add_gaussian_noise(image, variance=0.01):
    """Add Gaussian noise to an image."""
    noisy_image = util.random_noise(
        image,
        mode="gaussian",
        var=variance
    )
    return noisy_image


def display_images(original, noisy):
    """Display original and noisy images."""

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(noisy, cmap="gray")
    plt.title("Noisy Image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()
