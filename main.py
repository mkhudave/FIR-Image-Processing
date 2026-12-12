
import os
import csv
import matplotlib.pyplot as plt

from image_processing import (
    load_image,
    add_gaussian_noise
)

from filters import (
    design_window_filter,
    design_frequency_sampling_filter,
    design_equiripple_filter,
    apply_fir_filter,
    calculate_frequency_response
)

from evaluation import (
    print_results,
    find_best_method
)


# ==========================================
# PROJECT SETTINGS
# ==========================================

RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    # 1. Load original image
    original = load_image()

    # 2. Add Gaussian noise
    noisy = add_gaussian_noise(
        original,
        variance=0.01
    )

    # 3. Design FIR filters
    window = design_window_filter()

    frequency = design_frequency_sampling_filter()

    equiripple = design_equiripple_filter()

    # 4. Apply filters
    filtered_window = apply_fir_filter(
        noisy, window
    )

    filtered_frequency = apply_fir_filter(
        noisy, frequency
    )

    filtered_equiripple = apply_fir_filter(
        noisy, equiripple
    )

    # 5. Store all images
    results = {
        "Noisy Image": noisy,
        "Window Method": filtered_window,
        "Frequency Sampling": filtered_frequency,
        "Equiripple Method": filtered_equiripple
    }

    # 6. Display image comparison
    images = [
        original,
        noisy,
        filtered_window,
        filtered_frequency,
        filtered_equiripple
    ]

    titles = [
        "Original Image",
        "Noisy Image",
        "Window Method",
        "Frequency Sampling",
        "Equiripple Method"
    ]

    plt.figure(figsize=(15, 9))

    for i, image in enumerate(images):

        plt.subplot(2, 3, i + 1)

        plt.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "image_comparison.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

    # 7. Save individual images
    for name, image in results.items():

        filename = (
            name.lower()
            .replace(" ", "_")
            + ".png"
        )

        plt.imsave(
            os.path.join(RESULTS_DIR, filename),
            image,
            cmap="gray",
            vmin=0,
            vmax=1
        )

    # 8. Evaluate image quality
    print_results(original, results)

    scores = find_best_method(
        original,
        results
    )

    # 9. Save evaluation results to CSV
    csv_path = os.path.join(
        RESULTS_DIR,
        "evaluation_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Method",
            "MSE",
            "PSNR (dB)",
            "SSIM"
        ])

        for name, metrics in scores.items():

            writer.writerow([
                name,
                metrics["MSE"],
                metrics["PSNR"],
                metrics["SSIM"]
            ])

    # 10. Frequency response analysis
    filters = {
        "Window Method": window,
        "Frequency Sampling": frequency,
        "Equiripple Method": equiripple
    }

    plt.figure(figsize=(12, 6))

    for name, coefficients in filters.items():

        freq, magnitude, phase = (
            calculate_frequency_response(coefficients)
        )

        plt.plot(
            freq,
            magnitude,
            label=name
        )

    plt.title("FIR Filters - Magnitude Frequency Response")
    plt.xlabel("Frequency (cycles/sample)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "magnitude_response.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

    # 11. Phase response comparison
    plt.figure(figsize=(12, 6))

    for name, coefficients in filters.items():

        freq, magnitude, phase = (
            calculate_frequency_response(coefficients)
        )

        plt.plot(
            freq,
            phase,
            label=name
        )

    plt.title("FIR Filters - Phase Response")
    plt.xlabel("Frequency (cycles/sample)")
    plt.ylabel("Phase (radians)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "phase_response.png"
        ),
        dpi=300
    )

    plt.show()
    plt.close()

    print("\nPROJECT COMPLETED SUCCESSFULLY!")

    print("All results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
