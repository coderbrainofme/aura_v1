import os
import re
import shutil
from aura.core.enums import Timeframe

SOURCE_DIR = "historical_data"
TARGET_BASE_DIR = "data/raw"

def get_timeframe_enum_value(timeframe_str: str) -> str:
    """Converts a numerical timeframe string to its enum value string."""
    mapping = {
        "1": "M1",
        "5": "M5",
        "15": "M15",
        "30": "M30",
        "60": "H1",
        "240": "H4",
        "1440": "D1",
    }
    enum_member = mapping.get(timeframe_str)
    if enum_member:
        return Timeframe[enum_member].value
    raise ValueError(f"Unknown timeframe string: {timeframe_str}")

def organize_data():
    """
    Organizes historical data files from SOURCE_DIR into TARGET_BASE_DIR
    based on symbol and timeframe.
    """
    if not os.path.exists(SOURCE_DIR):
        print(f"Source directory '{SOURCE_DIR}' does not exist.")
        return

    for filename in os.listdir(SOURCE_DIR):
        if " (1)" in filename: # Ignore duplicate files
            print(f"Skipping duplicate file: {filename}")
            continue

        match = re.match(r"([A-Z0-9]+?)(\d+)\.csv", filename)
        if not match:
            print(f"Skipping unparseable file: {filename}")
            continue

        symbol = match.group(1)
        timeframe_num = match.group(2)

        try:
            timeframe_enum_value = get_timeframe_enum_value(timeframe_num)
        except ValueError as e:
            print(f"Skipping file {filename}: {e}")
            continue

        target_symbol_dir = os.path.join(TARGET_BASE_DIR, symbol)
        os.makedirs(target_symbol_dir, exist_ok=True)

        source_path = os.path.join(SOURCE_DIR, filename)
        target_filename = f"{timeframe_enum_value}.csv"
        target_path = os.path.join(target_symbol_dir, target_filename)

        shutil.move(source_path, target_path)
        print(f"Moved '{filename}' to '{target_path}'")

    print("Data organization complete.")

if __name__ == "__main__":
    organize_data()
