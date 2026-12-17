"""The 105 reading classes.

The paper trains its reader on 105 classes but does not list them. This set is
built from how Bangladeshi plates are written: ten digits, thirty class letters,
the word "metro" and the 64 districts. A district name is one class, because on
a plate it always appears as a whole word.
"""
DIGITS = list("০১২৩৪৫৬৭৮৯")
LETTERS = list("অইউএকখগঘঙচছজঝটঠডঢতথদনপফবভমযলসহ")
METRO = "মেট্রো"
DISTRICTS = """ঢাকা গাজীপুর নারায়ণগঞ্জ নরসিংদী মানিকগঞ্জ মুন্সিগঞ্জ টাঙ্গাইল কিশোরগঞ্জ
ফরিদপুর গোপালগঞ্জ মাদারীপুর রাজবাড়ী শরীয়তপুর চট্টগ্রাম কক্সবাজার রাঙ্গামাটি বান্দরবান
খাগড়াছড়ি ফেনী নোয়াখালী লক্ষ্মীপুর চাঁদপুর কুমিল্লা ব্রাহ্মণবাড়িয়া রাজশাহী নাটোর নওগাঁ
চাঁপাইনবাবগঞ্জ পাবনা সিরাজগঞ্জ বগুড়া জয়পুরহাট রংপুর দিনাজপুর ঠাকুরগাঁও পঞ্চগড় নীলফামারী
লালমনিরহাট কুড়িগ্রাম গাইবান্ধা খুলনা বাগেরহাট সাতক্ষীরা যশোর ঝিনাইদহ মাগুরা নড়াইল কুষ্টিয়া
চুয়াডাঙ্গা মেহেরপুর বরিশাল ভোলা পটুয়াখালী পিরোজপুর বরগুনা ঝালকাঠি সিলেট মৌলভীবাজার হবিগঞ্জ
সুনামগঞ্জ ময়মনসিংহ জামালপুর শেরপুর নেত্রকোনা""".split()
METRO_CITIES = ["ঢাকা", "চট্টগ্রাম", "রাজশাহী", "খুলনা", "সিলেট", "বরিশাল"]

CLASSES = DIGITS + LETTERS + [METRO] + DISTRICTS
INDEX = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == len(INDEX) == 105

_TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def ascii_digits(text: str) -> str:
    """Bangla digits to 0-9, for searching and sorting the log."""
    return text.translate(_TO_ASCII)
