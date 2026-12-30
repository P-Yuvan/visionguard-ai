"""Generate deterministic synthetic inspection images and CNC sensor telemetry."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA = ROOT / "data"


def make_plate(defective: bool, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    height, width = 420, 640
    x = np.linspace(0, 1, width, dtype=np.float32)
    gradient = 115 + 70 * (1 - np.abs(x - 0.5) * 1.7)
    image = np.tile(gradient, (height, 1))
    image += rng.normal(0, 5, (height, width))
    image = np.clip(image, 0, 255).astype(np.uint8)
    for y in range(0, height, 5):
        shade = int(rng.integers(-9, 10))
        cv2.line(image, (0, y), (width, y), int(np.clip(150 + shade, 0, 255)), 1)
    image = cv2.GaussianBlur(image, (3, 3), 0.5)
    if defective:
        cv2.polylines(image, [np.array([[85, 95], [150, 117], [212, 108], [275, 145], [338, 133]], np.int32)], False, 38, 3)
        cv2.polylines(image, [np.array([[430, 250], [402, 280], [418, 315], [380, 353], [365, 382]], np.int32)], False, 30, 2)
        cv2.line(image, (84, 93), (337, 131), 235, 1)
        for cx, cy, radius in [(500, 94, 5), (525, 111, 4), (480, 122, 3), (518, 137, 4), (492, 151, 3)]:
            cv2.circle(image, (cx, cy), radius, 48, -1)
            cv2.circle(image, (cx - 1, cy - 1), max(1, radius // 2), 225, 1)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def generate_samples() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ASSETS / "sample_clean_part.png"), make_plate(False))
    cv2.imwrite(str(ASSETS / "sample_defective_part.png"), make_plate(True))

    rng = np.random.default_rng(551)
    rows = 50
    frame = pd.DataFrame({
        "timestamp": pd.date_range(end=pd.Timestamp.now().floor("min"), periods=rows, freq="5min"),
        "spindle_temp_c": np.clip(rng.normal(68, 3, rows), 58, 76),
        "vibration_mm_s": np.clip(rng.normal(1.7, 0.25, rows), 1.0, 2.4),
        "motor_current_amp": np.clip(rng.normal(12, 1.1, rows), 9, 15),
        "rpm": np.clip(rng.normal(1800, 45, rows), 1680, 1920),
    })
    frame.loc[rows - 1, ["spindle_temp_c", "vibration_mm_s", "motor_current_amp", "rpm"]] = [94.0, 6.2, 19.8, 1510.0]
    frame.to_csv(DATA / "machine_sensors.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")


if __name__ == "__main__":
    generate_samples()
    print(f"Generated sample images in {ASSETS} and telemetry in {DATA}.")
