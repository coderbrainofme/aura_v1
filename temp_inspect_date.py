import pandas as pd

file_path = 'data/raw/XAUUSD/4h.csv'

with open(file_path, 'r') as f:
    for i, line in enumerate(f):
        try:
            # Split the line by tab and get the first element (the date string)
            date_string = line.strip().split('\t')[0]
            pd.to_datetime(date_string)
        except Exception as e:
            print(f"Error on line {i+1}:")
            print(f"  Line content: {line.strip()}")
            print(f"  Date string: {date_string}")
            print(f"  Error: {e}")
            break # Stop after the first error
