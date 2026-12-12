
import numpy as np

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)


def evaluate_image(original, processed):

    mse = mean_squared_error(
        original,
        processed
    )

    psnr = peak_signal_noise_ratio(
        original,
        processed,
        data_range=1.0
    )

    ssim = structural_similarity(
        original,
        processed,
        data_range=1.0
    )

    return mse, psnr, ssim


def print_results(original, results):

    print("\nIMAGE QUALITY EVALUATION")
    print("=" * 75)

    print(
        f"{'Method':<25}"
        f"{'MSE':<15}"
        f"{'PSNR (dB)':<15}"
        f"{'SSIM':<15}"
    )

    print("-" * 75)

    for name, image in results.items():

        mse, psnr, ssim = evaluate_image(
            original,
            image
        )

        print(
            f"{name:<25}"
            f"{mse:<15.6f}"
            f"{psnr:<15.4f}"
            f"{ssim:<15.4f}"
        )

    print("=" * 75)


def find_best_method(original, results):

    scores = {}

    for name, image in results.items():

        if name == "Noisy Image":
            continue

        mse, psnr, ssim = evaluate_image(
            original,
            image
        )

        scores[name] = {
            "MSE": mse,
            "PSNR": psnr,
            "SSIM": ssim
        }

    best_mse = min(
        scores,
        key=lambda x: scores[x]["MSE"]
    )

    best_psnr = max(
        scores,
        key=lambda x: scores[x]["PSNR"]
    )

    best_ssim = max(
        scores,
        key=lambda x: scores[x]["SSIM"]
    )

    print("\nBEST RESULTS")
    print("-" * 40)

    print("Best MSE:", best_mse)
    print("Best PSNR:", best_psnr)
    print("Best SSIM:", best_ssim)

    return scores
