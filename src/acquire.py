import os
import urllib.request
import pandas as pd

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
RAW_PATH = "data/raw/hotel_bookings.csv"
SAMPLE_PATH = "data/raw/sample.csv"


def acquire():
    os.makedirs("data/raw", exist_ok=True)
    print("Downloading dataset...")
    urllib.request.urlretrieve(URL, RAW_PATH)

    df = pd.read_csv(RAW_PATH)
    print("Rows:", df.shape[0], "| Columns:", df.shape[1])

    df.sample(500, random_state=42).to_csv(SAMPLE_PATH, index=False)
    print("Saved full data to", RAW_PATH)
    print("Saved 500-row sample to", SAMPLE_PATH)


if __name__ == "__main__":
    acquire()