"""
Mock Solar Data Generator
Generates realistic 1-minute solar telemetry matching the exact Campbell Scientific
.dat file format used by Andrade et al. (2023).

This enables complete end-to-end development, pipeline verification, and unit tests
without waiting for external dataset permissions.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import DATA_SAMPLE_DIR, RANDOM_SEED


def generate_solar_day(date_str: str, rng: np.random.RandomState) -> pd.DataFrame:
    """Generates 1,440 1-minute records for a single day with realistic diurnal curves."""
    timestamps = pd.date_range(start=f"{date_str} 00:00:00", end=f"{date_str} 23:59:00", freq="1min")
    minutes_of_day = timestamps.hour * 60 + timestamps.minute

    # Solar irradiance bell curve (sunrise ~6:00 (360m), sunset ~18:00 (1080m), peak at 12:00 (720m))
    solar_elevation = np.maximum(0, np.sin((minutes_of_day - 360) / 720 * np.pi))
    peak_irradiance = rng.uniform(750, 1050)  # W/m^2 on clear sky
    cloud_noise = rng.uniform(0.7, 1.0, size=len(timestamps)) if rng.rand() > 0.3 else rng.uniform(0.2, 0.9, size=len(timestamps))
    
    irradiance = peak_irradiance * (solar_elevation ** 1.3) * cloud_noise
    irradiance = np.where(solar_elevation > 0, irradiance, 0.0)

    # Cell temperature follows ambient + heating from irradiance
    ambient_temp = 22.0 + 8.0 * np.sin((minutes_of_day - 540) / 720 * np.pi) + rng.normal(0, 0.5, len(timestamps))
    cell_temp = ambient_temp + (irradiance * 0.03) + rng.normal(0, 0.3, len(timestamps))

    # PV Power output (5 kW system)
    # Power = Area * Efficiency * Irradiance * Temperature_derating
    temp_derate = 1.0 - 0.004 * np.maximum(0, cell_temp - 25.0)
    ideal_power = (irradiance / 1000.0) * 5000.0 * temp_derate
    power_noise = rng.normal(0, 15.0, len(timestamps))
    pv_power = np.maximum(0.0, ideal_power + power_noise)
    pv_power = np.where(irradiance > 5.0, pv_power, 0.0)

    df = pd.DataFrame({
        "TIMESTAMP": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "RECORD": np.arange(len(timestamps)),
        "Radiacao_Avg": np.round(irradiance, 2),
        "Temp_Cel_Avg": np.round(cell_temp, 2),
        "Potencia_FV_Avg": np.round(pv_power, 2)
    })
    return df


def save_as_campbell_dat(df: pd.DataFrame, output_path: Path):
    """
    Saves dataframe matching the Campbell Scientific TOA5 format:
    Line 1: Logger header info
    Line 2: Column names
    Line 3: Units
    Line 4: Aggregation type
    Line 5+: Data rows
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header_line_1 = '"TOA5","Sistema_5kW","CR1000","12345","CR1000.Std.27","CPU:programa.CR1","12345","Minuto"\n'
    header_line_2 = '"TIMESTAMP","RECORD","Radiacao_Avg","Temp_Cel_Avg","Potencia_FV_Avg"\n'
    header_line_3 = '"TS","RN","W/m^2","Deg C","W"\n'
    header_line_4 = '"","","Avg","Avg","Avg"\n'

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header_line_1)
        f.write(header_line_2)
        f.write(header_line_3)
        f.write(header_line_4)
        df.to_csv(f, header=False, index=False)


def generate_sample_dataset(num_days: int = 14, output_dir: Path = DATA_SAMPLE_DIR):
    """Generates a multi-day mock dataset for pipeline development and testing."""
    rng = np.random.RandomState(RANDOM_SEED)
    dates = pd.date_range("2021-01-01", periods=num_days, freq="D").strftime("%Y-%m-%d")
    
    print(f"Generating {num_days} days of 1-minute mock solar data in: {output_dir}")
    for date in dates:
        df_day = generate_solar_day(date, rng)
        year = date[:4]
        out_file = output_dir / f"Ano {year}" / f"Dados_5kW_{date}.dat"
        save_as_campbell_dat(df_day, out_file)
    print(f"Successfully generated {num_days * 1440:,} records across {num_days} .dat files.")


if __name__ == "__main__":
    generate_sample_dataset(num_days=14)
