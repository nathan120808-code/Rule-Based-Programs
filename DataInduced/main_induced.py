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
CLASSES = ["unacc", "acc", "good", "vgood"]                              # the four classes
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

#the learner - this segment covers all the necessary functions on how the program would learn
#a rule's conditions is stored as a tuple of {attribute, value} pairs
#all the conditions must hold (AND), and each should test ONE value

def matches(conditions, car):
    """
    this checks whether the car satisfies every condition of a rule
    """
    return all(car[attr] == value for attr, value in conditions)

def laplace(covered):
    """
    scores a group of cars that a potential rule covers
    """
    counts = Counter(car['class'] for car in covered)
    best_class = max(CLASSES, key=lambda c: (counts[c], -CLASSES.index(c)))
    #laplace estimate formula
    return best_class, (counts[best_class] + 1) / (len(covered) + len(CLASSES))

def rule_finder(examples, beam, max_conditions, min_coverage):
    """
    searhces for the best rule based of the 80% training data

    how this works is it starts from an empty rule, attempting to repeatedly add one (attribute = value) condition
    to each logged candidate, laplace() then scores every new candidate, keep the top 'beam' and remember the best rule seen at every length
    """

    selectors = [(attr, value) for attr in ATTRS for value in VALID[attr]]
    best = None
    frontier = [()] #empty rulebase
    for _ in range(max_conditions):
        candidates = {}
        for conditions in frontier:
            used = {attr for attr, _ in conditions} #doesnt test the same attr twice for one rule
            covered = [e for e in examples if matches(conditions, e)]
            for attr, value in selectors:
                if attr in used:
                    continue
            #sorting makes ("a",1),("b",2) and ("b",2),("a",1) the same candidate
                new = tuple(sorted(conditions + ((attr, value),)))
                if new in candidates:
                    continue
                subset = [e for e in covered if e[attr] == value]
                if len(subset) < min_coverage:
                    continue
                label, score = laplace(subset)
                candidates[new] = (score, len(subset), label)
        if not candidates:
            break
        ranked = sorted(candidates.items(), key = lambda kv: (-kv[1][0], -kv[1][1], len(kv[0]), kv[0]))
        frontier = [conds for conds, _ in ranked[:beam]] #keeps only the most promising rule

        top = ranked[0]
        if best is None or (top[1][0], top[1][1]) > (best[1][0], best[1][1]):
            best = top
    return best

def learn_rules(train, beam=3, max_conditions=4, min_coverage=2, min_score=0.5):
    """this function learns the whole ordered rule list through sequential covering(basically builds its own set of if-then rules one at a time)

        it finds the best rule, stores it, remove the cars it covers then cycles back
    """
    remaining = list(train)
    rules = []
    while remaining:
        found = rule_finder(remaining, beam, max_conditions, min_coverage)
        if found is None or found[1][0] < min_score:
            break
        conditions, (score, coverage, label) = found
        rules.append({f"conditions": [list(c) for c in conditions], "class": label,
                      "laplace": round(score, 4), "covered_training": coverage})
        remaining = [e for e in remaining if not matches(conditions, e)] #seperate and conquer

    pool = remaining if remaining else train
    default = max(CLASSES, key=lambda c: (sum(e['class'] == c for e in pool), - CLASSES.index(c)))
    return rules, default

def classify(car, rules, default):
    """
    similarly with the hardcoded program it classifies the car but instead of using the existing six attrb - it uses teh rules it learned
    """

    for number, rule in enumerate(rules, start=1):
        if all(car[attr] == value for attr, value in rule['conditions']):
            return {"class": rule['class'], 'rule_no': number}
    return {"class": default, "rule_no": None}

#scoring
def score(truths, preds):
    """
    computes the evaluation methods (truths and predictions) this returns a dictionary with accuracy, macro-f1, per-class precision/recall/f1, the reported lables, and ocnfusion counts

    it might seem extra but accuracy hide how the rare classes good and vgood fare, this it to ensure teh scoring is fair and equal
    """
    n = len(truths)
    labels = [c for c in CLASSES if c in set(truths) | set(preds)]
    confusion = Counter(zip(truths, preds))
    per_class = {}
    for label in labels:
        tp = confusion[(label, label)] #correctly labelled
        fp = sum(confusion[(t,label)] for t in labels if t != label) #wrongly labelled
        fn = sum(confusion[(label,p)] for p in labels if p != label) #missed label

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    #returns all the necessary values to be accessed by other functions - these are to be passed
    return {
        "n": n,
        "labels": labels,
        "confusion": confusion,
        "per_class": per_class,
        "accuracy":sum(t == p for t, p in zip(truths, preds)) / n,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class)
    }

def rule_text(rule):
    """
    turns a learned rule into text teh user can read (eg: 'IF safety = med AND person = 2 THEN acc')

    this only fires if the user wants to print the rules
    """
    conds = ' AND '.join(f"{a} = {v}" for a, v in rule['conditions'])
    return f"IF {conds} THEN {rule['class']}"

def report(summary,rules,default, defaults_used):
    """
    prints resuts for user
    """

    print(f"\nCars scored: {summary['n']}")
    print(f"Accuracy : {summary['accuracy']:.4f}")
    print(f"Macro-f1 : {summary['macro_f1']:.4f}")
    print(f"\n{'class':<8}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")

    for label in summary['labels']:
        row = summary["per_class"][label]
        print(f"{label:<8}{row['precision']:>10.3f}{row['recall']:>9.3f}"
              f"{row['f1']:>8.3f}{row['support']:>9}")

    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(f"{'':<8}" + "".join(f"{p:>8}" for p in summary["labels"]))
    for t in summary["labels"]:
        print(f"{t:<8}" + "".join(f"{summary['confusion'][(t, p)]:>8}" for p in summary["labels"]))
    avg = sum(len(r["conditions"]) for r in rules) / len(rules) if rules else 0.0
    print(f"\nRule base: {len(rules)} rules (plus a default of '{default}'), "
          f"{avg:.2f} conditions per rule on average")
    print(f"Coverage: {defaults_used} of {summary['n']} test cars "
          f"({defaults_used / summary['n']:.1%}) fell to the default class")



def print_fidelity(truths,induced_preds,compare_path):
    """
    measures how closely this program imitates hardcoded rules( takes true classes, induced predictions, and the path to the json file made by hard_coded rules)

    NOTE: fiedlity measures agreement with hard-coded NOT accuracy (utilising a criterion from Andrews et al (1955))
    """

    with open(compare_path, encoding="utf-8") as handle:
        other = json.load(handle)

        #fidelity checks between hardcoded and data induced test set
        if len(other) != len(induced_preds):
            sys.exit(f"{compare_path} has {len(other)} rows but {len(induced_preds)} were scored; "
                     "both programs must use the same test_set.json")

        if [row["true"] for row in other] != truths:
            sys.exit(f"{compare_path} does not line with this set (true labels differ)"
                        "run both programs on test_set.json")

        hard = [row["predicted"] for row in other]
        agree = sum(a == b for a,b in zip(induced_preds, hard))
        print(f"\nfidelity to hard-coded program (agreement on test set)"
            f"{agree}/{len(hard)} = {agree / len(hard):.4f}")

        for label in CLASSES:
            idx = [i for i, h in enumerate(hard) if h == label]
            if idx:
                hit = sum(induced_preds[i] == label for i in idx)
                print(f" where hard-coded rules says {label:<6}: induced agrees {hit}/{len(idx)}")
            
#commands
def main():
    """
    all necessary bits to run the entire program

    commands: --beam, --max-conditions, --min-coverage, --min-score(learning settings)

    --out - saves each car's true and predicted class
    --rules-out - save the learned rules as json
    --compare - predictions.json from hardcoded rules py file to show fidelity
    """

    parser = argparse.ArgumentParser(description="Data Induced (CN2 Inspired) car classifier")
    #commands
    parser.add_argument("--train", required=True, help="train.json (80%% split for training)")
    parser.add_argument("--test", required=True, help="test.json (20%% split for testing)")
    parser.add_argument("--beam", type=int, default=3, help="beam width (3 def)")
    parser.add_argument("--max-conditions", type=int, default=4, help="max condition per rule 4")
    parser.add_argument("--min-score", type=float, default= 0.5, help="min laplace score to keep a rule, def at 0.5")
    parser.add_argument("--min-coverage", type=int, default=2, help="minimum amouunt of cars to train, def 2")
    parser.add_argument("--out", help="write per-car predicctions to this json file")
    parser.add_argument("--rules-out", help="wrotes the learned rule to this json file")
    parser.add_argument("--compare", help="predictions.json from hard-coded rules for fidelity")

    args = parser.parse_args()

    train, test= load_json(args.train), load_json(args.test) #learning uses only the training set, the test set isnt used
    rules, default = learn_rules(train, args.beam, args.max_conditions, args.min_coverage, args.min_score)

    print(f"Learned {len(rules)} rules from {len(train)} training cars"
          f"(beam = {args.beam}, max conditions = {args.max_conditions}, min score = {args.min_score}, min coverage = {args.min_coverage}")

    for number, rule in enumerate(rules[:25], start=1):
        print(f" {number:>2}. {rule_text(rule)}  [covers {rule['covered_training']} in training]")
    if len(rules) > 25:
        print(f" ... {len(rules) - 25} more (use --rules-out to save all)")
    print(f" default: {default}")

    results = [classify(car,rules,default) for car in test]
    truths = [car["class"] for car in test]
    preds = [r["class"] for r in results]
    defaults_used = sum(r["rule_no"] is None for r in results)

    report(score(truths, preds), rules, default, defaults_used)
    if args.compare:
        print_fidelity(truths,preds,args.compare)

    if args.out:
        #one row per test car in test-file order, so it follows the format of test_set.json
        rows = [{"index": i, "true": t, "predicted": p} for i, (t,p) in enumerate(zip(truths,preds))]
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
        print(f"\nPredictions are written to {args.out}")

    if args.rules_out:
        with open(args.rules_out, "w", encoding="utf-8") as handle:
            json.dump({"rules": rules, "default": default}, handle, indent=2)
        print(f"Rules written to {args.rules_out}")

if __name__ == "__main__":
    main()

#USE THIS COMMAND TO RUN - run this first before running other commands
# python DataInduced\main_induced.py --train DataInduced\train_2.json --test DataInduced\test_set_2.json - RUN ANY COMMAND AFTER THIS (along with file location)


#TO COMPARE FIDELITY
#python DataInduced\main_induced.py --train DataInduced\train_2.json --test DataInduced\test_set_2.json --compare hard_preds.json
