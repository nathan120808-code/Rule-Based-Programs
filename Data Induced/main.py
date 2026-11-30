"""
This program is for the data-induced segment - comparing how accurate it could replicate the results from the hard-coded program. 

Its purpose is to learn the if-then rules from the 80 split data, then similary test its capabilities with the 20%

This program adopts a similar style to CN2 - specifically its the ordered rule list
"""


#libraries
import argparse
import json
import sys
from collections import Counter

#vocabulary
#NOTE: this time I am adopting the doors attribute into this program.
ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]   # the six inputs
CLASSES = ["unacc", "acc", "good", "vgood"]                              # the four answers
# Allowed words for each attribute (from the dataset documentation). The learner builds its
# candidate conditions from these, and load_json() uses them to reject malformed records.
VALID = {
    "buying":   ["vhigh", "high", "med", "low"],
    "maint":    ["vhigh", "high", "med", "low"],
    "doors":    ["2", "3", "4", "5more"],
    "persons":  ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety":   ["low", "med", "high"],
}

#data loading
def normalise(record):
    """tidy up the data so attributes still match the vocabulary"""
    clean = {}
    for key, value, in record.items():
        key, value = str(key).strip().lower(), str(value).strip().lower()
        if key == "doors" and value == "5-more":
            value = "5more"
        if key == "class" and value == "v-good":
            value="vgood"
        clean[key] = value
    return clean

def load_json(path):
    """
    reads either json files (80 train or 20 test) and validates each record
    """

    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data,list):
        sys.exit(f"{path}: the json file must contain data")
    records = [normalise(r) for r in data]
    for index, record in enumerate(records):
        for attr in ATTRS + ['class']:
            if attr not in record:
                sys.exit(f"{path}: record {index} is mixxing '{attr}")
        for attr in ATTRS:
            if record[attr] not in VALID[attr]:
                sys.exit(f"{path}: record {index} has {attr} = '{record[attr]},"
                         f"expected one of {VALID[attr]}")
    return records