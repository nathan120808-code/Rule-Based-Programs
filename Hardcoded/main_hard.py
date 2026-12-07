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
import os
import argparse
from collections import Counter

"""VOCAB GATHERED FROM DOCUMENTATION"""

ATTRS = ["price", "maint", "doors", "persons", "boot", "safety"]
CLASSES = ["unacc", "acc", "good", "vgood"]

VALID = {
    "price":   ["vhigh", "high", "med", "low"],
    "maint":    ["vhigh", "high", "med", "low"],
    "doors":    ["2", "3", "4", "5more"],
    "persons":  ["2", "4", "more"],
    "boot": ["small", "med", "big"],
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
#default values as a fallback
PRICE_DEF = "price_med"

#layer 1b, comfort rules covering capacity and boot
COMFORT_RULES=[
    ({"persons":{"2"}, "boot": {"small"}}, "comfort_low"),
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
    ({"safety": {"safety_high"}, "comfort": {"comfort_med", "comfort_high"}}, "tech_high")
]
TECH_DEF = "tech_med"

#layer 3, final class conclusion from tech and price
CLASS_RULES = [
    ({"tech": {"tech_low"}},"unacc"),
    ({"price": {"price_high"}, "tech": {"tech_high"}},"acc"),
    ({"price": {"price_high"}},"unacc"),
    ({"price": {"price_low"},"tech": {"tech_high"}},"vgood"),
    ({"price": {"price_med"},"tech": {"tech_high"}},"good"),
    ({"price": {"price_low"},"tech": {"tech_med"}},"good"),
    ({"price": {"price_med"},"tech": {"tech_med"}},"acc"),
]
CLASS_DEF = "acc"


LAYERS = [
    ("price",        PRICE_RULES,   PRICE_DEF),
    ("comfort",      COMFORT_RULES, COMFORT_DEF),
    ("safety",       SAFETY_RULES,  SAFETY_DEF),
    ("tech",         TECH_RULES,    TECH_DEF),
    ("class",        CLASS_RULES,   CLASS_DEF),
]

#inference engine 
def deploy_rule(facts,rules,default):
    """this function goes through all the rules and references it against the inputted car's known facts - the moment it finds a matching criteria the rule fires, returning true, if not it goes back to the default values returning false"""
    for number, (condition, conclusion) in enumerate(rules, start=1):
        #a rule fires only if every attribute in its conditions has an allowed value(aka the conclusion)
        if all(facts.get(attr) in allowed for attr, allowed in condition.items()):
            return conclusion, number
    return default, None #falls back to default values if none of the conditions are met in the rules

def classify(car):
    """classifies one car with a dict seperated into six attrb"""
    facts= {attr: car[attr] for attr in ATTRS} #start with the existing attributes
    trace= []
    defaults_used = 0
    for fact_name, rules, default in LAYERS: #for all rules form rulebase
        value, rule_no = deploy_rule(facts, rules, default)
        facts[fact_name] = value
        trace.append((fact_name, value, rule_no))
        if rule_no is None:
            defaults_used += 1
    return {"class": facts["class"], "defaults_used": defaults_used, "trace": trace}

#input handler
def clean(record):
    """strips down and tidies values so v-good still gets accepted"""
    cleaned = {}
    for key, value in record.items():
        key = str(key).strip().lower()
        value = str(value).strip().lower()

        if key == "class" and value == "v-good":
            value= "vgood"
        cleaned [key] = value
    return cleaned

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
    """ !scores the rule base on a list of labelled cars
        !it then returns a dict with six seperate classes

        accuracy, macro_f1       overall measures
        per_class                precision, recall, f1 and support for each class
        confusion                counts of (true class, predicted class) pairs
        layer_default            how often each layer fell to default value
        skipped                  records ignored
        predictions, truths      the two aligned lists, used for saving output
    """
    truths, preds, skipped = [],[],[]
    layer_default = Counter() #hwo often each layer falls back to default values
    for index, record in enumerate(records):
        issues = problems(record)
        if issues or "class" not in record:
            skipped.append((index, issues or ["missing 'class'"]))
            continue
        result = classify(record)
        truths.append(record['class'])
        preds.append(result['class'])
        for fact, _, rule_no in result["trace"]:
            if rule_no is None:
                layer_default[fact] += 1
    n = len(truths)
    if n == 0:
        #developed with gemini for this block
        #shows why every record was rejected(due to bug in development)
        print(f"All {len(skipped)} record(s) were rejected. First few reasons:") #first prints how many records were skipped
        for index, issues in skipped[:5]:
            print(f"  record {index}: {'; '.join(issues)}")
        if records: 
            print(f"First record, as the program sees it: {records[0]}")
        sys.exit("No valid labelled records to score")
    

    #only classes that actually happen as a true or predicted label are reported
    labels = [c for c in CLASSES if c in set(truths) | set(preds)]
    confusion = Counter(zip(truths, preds))
    report = {}

    for label in labels:
        tp=confusion[(label,label)] #correct label
        fp=sum(confusion[(t,label)] for t in labels if t != label) #wrong given label
        fn=sum(confusion[(label,p)] for p in labels if p != label) #missed label
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    #returns all classes
    return {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(truths, preds)) / n,
        "macro_f1": sum(v["f1"] for v in report.values()) / len(report),
        "per_class": report,
        "labels": labels,
        "confusion": confusion,
        "layer_defaults": layer_default,
        "skipped": skipped,
        "predictions": preds,
        "truths": truths, 
    }

def rule_stats():
    """measures size of rule base (essential for comprehensibiltiy measures from the literature review)"""
    rules = [conditions for _, layer_rules, _ in LAYERS for conditions, _ in layer_rules] # _ is ap lace holder varaible
    return {
        "layers": len(LAYERS), #length of all rule layers
        "rules": len(rules), #length of each rules
        "avg_conditions_per_rule": sum(len(c) for c in rules) /  len(rules) #average condition from each rule
    }

def results(summary):
    """prints the results taken from evaluation()"""
    print(f"\nCars scored: {summary['n']}")
    if summary["skipped"]:
        print(f"Skipped {len(summary['skipped'])} invalid record(s); first few:")
        for index, issues in summary["skipped"][:5]:
            print(f" record {index}: {'; '.join(issues)}")
    print(f"Accuracy : {summary['accuracy']:.4f}")
    print(f"Macro-f1 : {summary['macro_f1']:.4f}")
    print(f"\n{'class':<8}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for label in summary["labels"]:
        row = summary["per_class"][label]
        print((f"{label:<8}{row['precision']:>10.3f}{row['recall']:>9.3f}"
              f"{row['f1']:>8.3f}{row['support']:>9}"))
    print(f"\nConfusion matrix (rows = true, columns = predicted)")
    print(f"{'':>8}" + "".join(f"{p:>8}" for p in summary['labels']))
    for t in summary["labels"]:
        print(f"{t:<8}" + "".join(f"{summary['confusion'][(t, p)]:>8}" for p in summary["labels"]))
    for fact_name, _, _ in LAYERS:
        count = summary["layer_defaults"][fact_name]
        print(f"{fact_name:<13}{count:>5} ({count / summary['n']:.1%})")
    print(" Coverage metric = the 'class' row: cars no final-layer rule could classify \n" \
        " Defaults in the other layers are medium levels")
    stats = rule_stats()
    print(f"rule base: {stats['rules']} rules in {stats['layers']} layers,"
          f"{stats['avg_conditions_per_rule']:.2f} conditions per rule on average")

#command line
def car_prompter():
    """prompts the user for the 6 attributes that describe any car they like"""
    car = {}
    for attr in ATTRS: #for all attributes
        while True:
            value = input(f"{attr} {VALID[attr]}: ").strip().lower()
            #if value exists in vocab
            if value in VALID[attr]:
                car[attr] = value
                break
            print(" Not a valid attribute value")
    return car

def main():
    """displays all the command options and their corresponding function, also runs them"""
    parser = argparse.ArgumentParser(description="Hard-Coded Rule Base for Car Evaluation Data")
    parser.add_argument("--test",default="test_set.json", help = "runs local 20% test file on program(check if test_set.json is in local folder)")
    parser.add_argument("--out", help = "write out per-car prediction to this JSON file")    
    parser.add_argument("--interact", action="store_true", help="manual user input of car classes")
    parser.add_argument("--stats", action="store_true", help="print rule stats")

    args = parser.parse_args()
    #the following blocks cover each command

    #for stats command
    if args.stats:
        print(rule_stats())
        return
    #for interact command
    if args.interact:
        result = classify(car_prompter())
        print("\nRules fired")
        for fact, value, rule_no in result["trace"]:
            source= f"rule {rule_no}" if rule_no else "default" #if rule_no is anythng else it falls back to default
            print(f" {fact:<13} = {value:<16} ({source})") #prints fact and value
        print(f"\nPredicted class - {result['class']}")
        return

    if not os.path.exists(args.test):
        parser.error("give --test test_set2.json, or use --stats or --interact")
    records = load_json(args.test)
    summary = evaluation(records)
    results(summary)

    if args.out:
        #one row per scored car, in test_file.json order so it doesnt seem confusing to read for user
        rows = [{'index': i, "true": t, "predicted": p}
                for i, (t,p) in enumerate(zip(summary["truths"], summary['predictions']))]
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(rows,handle, indent=2)
        print(f"\nPredictions to be written to {args.out}")

if __name__ == "__main__":
    main()

#NOTE: input this exact command if your interpreter is running globally, it requires folder location
#USE THIS COMMAND IN ORDER TO RUN - you can replace --test with other commands as you wish
#python Hardcoded\main_hard.py --test Hardcoded\test_set2.json

    

