"""
Chuyển thể CSVLogger từ repo chính thức uoguelph-mlrg/Cutout/util/misc.py,
cập nhật mở file Python 3 (`newline=""`) và xử lý scalar tensor an toàn.
"""

import csv
import os
from pathlib import Path


class CSVLogger:
    def __init__(self, args, fieldnames, filename="log.csv"):
        self.filename = filename
        dir_name = os.path.dirname(filename)
        if dir_name:
            Path(dir_name).mkdir(parents=True, exist_ok=True)
        self.csv_file = open(filename, "w", newline="", encoding="utf-8")

        # Ghi lại toàn bộ tham số dòng lệnh ở đầu file giống repo gốc
        writer = csv.writer(self.csv_file)
        for arg in vars(args):
            writer.writerow([arg, getattr(args, arg)])
        writer.writerow([""])

        self.writer = csv.DictWriter(self.csv_file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.csv_file.flush()

    def writerow(self, row):
        clean_row = {}
        for k, v in row.items():
            if hasattr(v, "item"):
                clean_row[k] = v.item()
            else:
                clean_row[k] = v
        self.writer.writerow(clean_row)
        self.csv_file.flush()

    def close(self):
        self.csv_file.close()
