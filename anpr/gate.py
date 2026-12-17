"""Who may enter, and what was seen."""
import csv
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook

from .charset import ascii_digits
from .reader import normalise

COLUMNS = ["Date", "Time", "Plate", "Plate (0-9)", "Confidence", "Decision"]


class AccessList:
    """A CSV with a `plate` column. Bangla or 0-9 digits both match."""

    def __init__(self, path=None):
        self.allowed = set()
        if path:
            with open(path, newline="", encoding="utf-8-sig") as f:
                self.allowed = {normalise(r["plate"]) for r in csv.DictReader(f) if r.get("plate")}

    def decide(self, reading):
        """Only a complete, listed plate opens the gate. Anything doubtful goes to a person."""
        if not reading.valid:
            return "CHECK"
        return "OPEN" if reading.key in self.allowed else "FLAG"


class ExcelLog:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.exists():
            self.book = load_workbook(self.path)
        else:
            self.book = Workbook()
            self.book.active.title = "Plates"
            self.book.active.append(COLUMNS)

    def add(self, reading, decision, when=None):
        when = when or datetime.now()
        row = [when.strftime("%Y-%m-%d"), when.strftime("%H:%M:%S"), reading.text,
               ascii_digits(reading.text), round(reading.score, 3), decision]
        self.book.active.append(row)
        self.book.save(self.path)
        return row


class GoogleSheetLog:
    """Section 4.2: the same rows in a shared Google Sheet. Needs `pip install gspread` and a service account."""

    def __init__(self, key_file, sheet_name):
        import gspread
        self.sheet = gspread.service_account(filename=key_file).open(sheet_name).get_worksheet(0)
        if not self.sheet.row_values(1):
            self.sheet.append_row(COLUMNS)

    def add(self, reading, decision, when=None):
        when = when or datetime.now()
        row = [when.strftime("%Y-%m-%d"), when.strftime("%H:%M:%S"), reading.text,
               ascii_digits(reading.text), round(reading.score, 3), decision]
        self.sheet.append_row(row)
        return row
