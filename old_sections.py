"""Commonly asked Income-tax Act, 1961 sections -> where the topic now sits in the 2025 Act.

Hand-made from the 2025 Act's section headings; it is NOT the official concordance and covers only
popular sections. ingest.py prints nothing about it: run `python old_sections.py` to list each pair
with its 2025 heading and eyeball it after changing anything."""
OLD_TO_NEW = {
    "10(13A)": "Schedule III", "44AA": "62", "44AB": "63", "44AD": "58", "44ADA": "58", "44AE": "58",
    "50C": "78", "54B": "83", "54EC": "85", "54F": "86", "80C": "123", "80CCC": "123", "80CCD": "124",
    "80D": "126", "80DD": "127", "80DDB": "128", "80E": "129", "80EE": "130", "80EEA": "131",
    "80EEB": "132", "80G": "133", "80GG": "134", "80TTA": "153", "80TTB": "153", "80U": "154",
    "87A": "156", "111A": "196", "112A": "198", "115BAC": "202", "115BAA": "200", "139A": "262",
    "194A": "393", "194C": "393", "194H": "393", "194I": "393", "194IA": "393", "194IB": "393",
    "194J": "393", "206C": "394", "234A": "423", "234B": "424", "234C": "425", "234E": "427",
    "234F": "428", "270A": "439", "276CC": "479",
}

if __name__ == "__main__":
    import json

    import config

    titles = {}
    for c in json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8")):
        titles.setdefault(c["section"] or c["title"].split(" - ")[0], c["title"])
    for old, new in OLD_TO_NEW.items():
        print(f"{old:>8} -> {new:<12} {titles.get(new, '!! NOT IN INDEX')}")
