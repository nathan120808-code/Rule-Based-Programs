"""ALGORITHM 1"""
#simple forward-chaininng rule base written through hand - the following rules use basic reasoning through what car owners consider in buying vehicles
#standard python library is utilised

#RULES - all are built on reasoning with the existing variables on the dataset
#format: ({condition}, conclusion)
#test_set is the 20% test split the program will train under, 80% train split wont be applied

"""
Commands to run program
    python hardcoded_rules.py --test test_set.json            # score the 20% test set
    python hardcoded_rules.py --test test_set.json --out predictions.json
    python hardcoded_rules.py --interactive                    # classify one car you type in
    python hardcoded_rules.py --describe                       # print rule statistics
"""
import json
import sys
import argparse
from collections import Counter

"""VOCAB GATHERED FROM DOCUMENTATION"""

ATTRS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
CLASSES = ["unacc", "acc", "good", "vgood"]

VALID = {
    "buying":   ["vhigh", "high", "med", "low"],
    "maint":    ["vhigh", "high", "med", "low"],
    "doors":    ["2", "3", "4", "5more"],
    "persons":  ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety":   ["low", "med", "high"],
}

"""RULE BASE"""
#done through common reasoning - each set as follows -> (conditions,conclusion)
#{condition -> set of accepted values for said condition}

#layer 1a, price_rules covering maintenance and price
PRICE_RULES = [
    ({"price" : {"vhigh"}, "maint": {"vhigh"}}, "price_high"),
    ({"price": {"low","med"}, "maint": {"low","med"}}, "price_low")
]
#default values
PRICE_DEF = "price_med"

#layer 1b, comfort rules covering capacity and boot
COMFORT_RULES=[
    ({"persons":{2}, "boot": {"small"}}, "comfort_low"),
    ({"persons":{"more"}, "boot": {"high"}}, "comfort_high")
]
COMFORT_DEF = "comfort_med"

#layer 1c, safety rules for safety
SAFETY_RULES = [
    ({"safety":{"low"}}, "safety_low"),
    ({"safety":{"high"}}, "safety_high")
]
SAFETY_DEF = "safety_med"

#layer 2, tech rules covering both comfort and safety
TECH_RULES = [
    ({"safety": {"safety_low"}, "comfort": {"comfort_low"}}, "tech_low"),
    ({"safety": {"safety_high"}, "comfort": {"comfort_med", "comfort_high"}}, "comfort_high")
]
TECH_DEF = "tech_med"

#layer 3, final class conclusion from tech and price
CLASS_RULES = [
    ({"tech": {"tech_low"}},"unacc"),
    ({"price": {"price_high"}, "tech": {"tech_high"}},"acc"),
    ({"price": {"price_high"}},"unacc"),
    ({"price": {"price_low"},"tech": {"tech_high"}},"vgood"),
    ({"price": {"price_medium"},"tech": {"tech_high"}},"good"),
    ({"price": {"price_low"},"tech": {"tech_medium"}},"good"),
    ({"price": {"price_medium"},"tech": {"tech_medium"}},"acc"),
]
CLASS_DEF = "acc"


LAYERS = [
    ("price",        PRICE_RULES,   PRICE_DEF),
    ("comfort",      COMFORT_RULES, COMFORT_DEF),
    ("safety_level", SAFETY_RULES,  SAFETY_DEF),
    ("tech",         TECH_RULES,    TECH_DEF),
    ("class",        CLASS_RULES,   CLASS_DEF),
]

#inference engine
def deploy_rule(facts,rules,default):
    """this function goes through all the rules and references it against the inputted car's known facts - the moment it finds a matching criteria the rule fires, returning true, if not it goes back to the default values returning false"""
    for number, (condition, conclusion) in enumerate(rules, start=1):
        if all(facts.get(attr) in allowed for attr, allowed in condition.items()):
            return conclusion, number
    return default, None #falls back to default values if none of the conditions are met in teh rules

def classify(car):
    """classifies one car with a dict seperated into six attrb"""
    facts= {attr: car[attr] for attr in ATTRS}
    trace= []
    defaults_used = 0
    for fact_name, rules, default in LAYERS: #for all rules form rulebase
        value, rule_no = apply_rules(facts, rules, default)
        facts[fact_name] = value
        trace.append((fact_name, value, rule_no))
        if rule_no is None:
            defaults_used += 1
    return {"class": facts["class"], "defaults_used": defaults_used, "trace": trace}

#input handler
def clean(record):
    """strips down and tidies values so v-good still gets accepted"""
    clean = {}
    for key, value in record.items():
        key = str(key).strip().lower()
        value = str(value).strip().lower()

        if key == "class" and value == "v-good":
            value= "vgood"
        clean [key] = value
    return clean

def problems(car):
    """list any attrb missing or value outside the vocab"""
    issues = []
    for attr in ATTRS:
        if attr not in car:
            issues.append(f"missing '{attr}'")
        elif car[attr] not in VALID[attr]:
            issues.append(f"{attr}= {car[attr]} not in {VALID[attr]}")
    return issues

def load_json(path):
    """loads local json file"""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        sys.exit("The JSON file must contain a list of records")
    return [clean(record) for record in data]

#METRICS
def evaluation(records):
    truths, preds, skipped = [],[],[]
    layer_default = Counter() #hwo often each layer falls back to default values
    for index, record in enumerate(records):
        issues = problems(record)
        if issues or "class" not in record:
            skipped.append((index, issues or ["missing 'class'"]))
            continue
        result = classify(record)
        truths.append(record['class'])
        preds.append(record['class'])
        for fact, _, rule_no in result["trace"]:
            if rule_no is None:
                layer_default[fact] += 1
    n = len(truths)
    if n == 0:
        sys.exit("No valid labelled records to score")

    labels = [c for c in CLASSES if c in set(truths) | set(preds)]
    confusion = Counter(zip(truths, preds))
    report = {}

    for label in labels:
        tp=confusion[(label,label)]
        fp=sum(confusion[(t,label)] for t in labels if t != label)
        fn=sum(confusion[(label,p)] for p in labels if p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    return {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(truths, preds)) / n,
        "macro_f1": sum(v["f1"] for v in report.values()) / len(report),
        "per_class": report,
        "labels": labels,
        "confusion": confusion,
        "layer_defaults": layer_defaults,
        "skipped": skipped,
        "predictions": preds,
        "truths": truths, 
    }

def rule_stats():
    rules = [conditions for _, layer_rules, _ in LAYERS for conditions, _ in layer_rules]


