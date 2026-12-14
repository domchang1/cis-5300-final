"""Generate deterministic fictional event pairs; no downloaded text or model API."""

import argparse
import calendar
import csv
import hashlib
import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

VERSION = "1.0.0"
RANDOM_SEED = 5300
CATEGORIES = ("negation", "antonym", "role_swap", "number", "date", "entity", "modality")
# lemma, past tense, past participle. Both directions of each contrast occur.
PREDICATES = (
    (("praise", "praised", "praised"), ("criticize", "criticized", "criticized")),
    (("support", "supported", "supported"), ("oppose", "opposed", "opposed")),
    (("help", "helped", "helped"), ("hinder", "hindered", "hindered")),
    (("encourage", "encouraged", "encouraged"), ("discourage", "discouraged", "discouraged")),
    (("defend", "defended", "defended"), ("attack", "attacked", "attacked")),
    (("protect", "protected", "protected"), ("endanger", "endangered", "endangered")),
    (("comfort", "comforted", "comforted"), ("distress", "distressed", "distressed")),
    (("reassure", "reassured", "reassured"), ("alarm", "alarmed", "alarmed")),
    (("admire", "admired", "admired"), ("dislike", "disliked", "disliked")),
    (("trust", "trusted", "trusted"), ("distrust", "distrusted", "distrusted")),
    # Challenge-only predicates; never present in train/dev/test generation.
    (("flatter", "flattered", "flattered"), ("insult", "insulted", "insulted")),
    (("motivate", "motivated", "motivated"), ("demoralize", "demoralized", "demoralized")),
    (("calm", "calmed", "calmed"), ("agitate", "agitated", "agitated")),
)
FIRST_NAMES = "Ada Amir Anika Aria Arun Ben Cora Dalia Dara Eli Ella Emir Esme Eva Farah Felix Finn Hana Hazel Hugo Idris Imani Iris Ivan Jade Jonah Jules Kai Kira Leah Lena Leon Liam Lina Luca Mara Maya Mina Mira Nadia Nia Noah Nora Omar Owen Priya Rafi Remy Rina Rosa Rowan Sana Sara Seth Sofia Tara Theo Vera Yara Zane".split()
LAST_NAMES = "Adler Ames Arlen Avery Banks Bell Blake Brook Calder Chen Clark Cole Cruz Dale Ellis Finch Ford Fox Frost Gale Grant Gray Green Hale Hart Hayes Hill Hope King Lane Lee Lin Marsh Miller Moss Nash North Park Quinn Reed Reid Rivers Rose Ross Rowan Sage Shaw Silva Stone Vale Vega Ward Wells West White Wood Young".split()
SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
FIELDS = ["pair_id", "seed_id", "pair_group_id", "sentence1", "sentence2", "label", "edit_type", "control_for", "split", "source", "changed_fields", "template1", "template2", "semantic1", "semantic2", "review_status"]


@dataclass(frozen=True)
class Event:
    actor: str
    patient: str
    predicate: int
    direction: int
    date: str
    minutes: int
    negated: bool
    possible: bool


def stable_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def words(number):
    if number < 20:
        return SMALL[number]
    return TENS[number // 10 * 10] + ("-" + SMALL[number % 10] if number % 10 else "")


def render(event, style):
    """style=(frame, passive, number_words, day_first). Same event for positives."""
    frame, passive, number_words, day_first = style
    lemma, past, participle = PREDICATES[event.predicate][event.direction]
    # Negation scopes over the entire dated/durational proposition. Avoid
    # 'did not help for exactly N minutes', whose duration scope is ambiguous.
    if passive:
        clause = f"{event.patient} was {participle} by {event.actor}"
    else:
        clause = f"{event.actor} {past} {event.patient}"
    year, month, day = map(int, event.date.split("-"))
    date = f"{day} {calendar.month_name[month]} {year}" if day_first else f"{calendar.month_name[month]} {day}, {year}"
    amount = words(event.minutes) if number_words else str(event.minutes)
    if frame == 0:
        body = f"On {date}, {clause} for exactly {amount} minutes"
    elif frame == 1:
        body = f"{clause} for exactly {amount} minutes on {date}"
    elif frame == 2:
        body = f"For exactly {amount} minutes on {date}, {clause}"
    elif frame == 3:
        body = f"{clause} on {date} for a period of exactly {amount} minutes"
    elif frame == 4:
        body = f"For a duration of exactly {amount} minutes, on {date}, {clause}"
    elif frame == 5:
        body = f"On the date {date}, {clause} for a duration of exactly {amount} minutes"
    else:
        raise ValueError(f"Unknown frame {frame}")
    if event.negated or event.possible:
        # Lowercase the initial adverb; leave proper names intact.
        if body.startswith(("On ", "For ")):
            body = body[0].lower() + body[1:]
        if event.negated:
            body = "it is not the case that " + body
        if event.possible:
            body = "it is possible that " + body
        body = body[0].upper() + body[1:]
    return body + "."


def foil(event, category, replacement_name):
    if category == "negation":
        return replace(event, negated=not event.negated)
    if category == "antonym":
        return replace(event, direction=1 - event.direction)
    if category == "role_swap":
        return replace(event, actor=event.patient, patient=event.actor)
    if category == "number":
        return replace(event, minutes=2 + (event.minutes - 2 + 17) % 89)
    if category == "date":
        year, rest = event.date.split("-", 1)
        return replace(event, date=f"{int(year) + 1}-{rest}")
    if category == "entity":
        return replace(event, actor=replacement_name)
    if category == "modality":
        return replace(event, possible=not event.possible)
    raise ValueError(category)


def make_rows():
    rng = random.Random(RANDOM_SEED)
    names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    rng.shuffle(names)
    pools = {"train": names[:400], "dev": names[400:480], "test": names[480:560], "challenge": names[560:680]}
    sizes = {"train": 480, "dev": 60, "test": 60, "challenge": 100}
    output = {}
    for split, size in sizes.items():
        rows = []
        frames = [4, 5] if split == "challenge" else [0, 1, 2, 3]
        styles = list(itertools.product(frames, [False, True], [False, True], [False, True]))
        for i in range(size):
            actor, patient, substitute = rng.sample(pools[split], 3)
            predicate = 10 + i % 3 if split == "challenge" else i % 10
            predicate_count = 3 if split == "challenge" else 10
            state = i // predicate_count
            event = Event(actor, patient, predicate, (state // 4) % 2,
                          f"{rng.randint(2015, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                          rng.randint(2, 90), bool(state % 2), bool((state // 2) % 2))
            seed = stable_id(asdict(event))
            anchor_style = rng.choice(styles)
            anchor = render(event, anchor_style)
            target_styles = [s for s in styles if render(event, s) != anchor]
            rng.shuffle(target_styles)
            used_targets = set()
            for category in CATEGORIES:
                # Distinct paraphrase controls, one for each negative, without identical pairs.
                target_style = next(s for s in target_styles if render(event, s) not in used_targets)
                used_targets.add(render(event, target_style))
                altered = foil(event, category, substitute)
                for label, target in [(1, event), (0, altered)]:
                    target_dict = asdict(target)
                    delta = sorted(k for k, value in asdict(event).items() if value != target_dict[k])
                    row = dict(zip(FIELDS, [
                        stable_id([seed, category, label]), seed, stable_id([seed, category]),
                        anchor, render(target, target_style), str(label),
                        "paraphrase" if label else category, category, split,
                        "fictional_event_templates_v1", json.dumps(delta),
                        json.dumps(anchor_style), json.dumps(target_style),
                        json.dumps(asdict(event), sort_keys=True), json.dumps(target_dict, sort_keys=True),
                        "independent_human_review_pending",
                    ]))
                    rows.append(row)
        rng.shuffle(rows)
        output[split] = rows
    return output


def write_tsv(path, rows, fields=FIELDS):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", quoting=csv.QUOTE_NONE, quotechar=None, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(destination):
    destination.mkdir(parents=True, exist_ok=True)
    splits = make_rows()
    for split, rows in splits.items():
        write_tsv(destination / f"{split}.tsv", rows)
    targeted = [r for r in splits["train"] if r["control_for"] in {"negation", "antonym"}]
    write_tsv(destination / "train_targeted.tsv", targeted)
    # Training examples only: review does not consume test or challenge items.
    queue = []
    for category, label, negated, possible in itertools.product(CATEGORIES, ["0", "1"], [False, True], [False, True]):
        queue.append(next(r for r in splits["train"] if r["control_for"] == category and r["label"] == label
                          and json.loads(r["semantic1"])["negated"] == negated and json.loads(r["semantic1"])["possible"] == possible))
    # Keep the populated status last so empty annotation cells are not trailing tabs.
    review_fields = FIELDS[:-1] + ["human_label", "fluent", "single_fact_edit", "reviewer", "notes"] + FIELDS[-1:]
    write_tsv(destination / "review_queue.tsv", queue, review_fields)
    manifest = {"version": VERSION, "random_seed": RANDOM_SEED, "generator": "code/scripts/build_fact_sensitive.py", "splits": {}}
    for name in [*splits, "train_targeted"]:
        rows = splits[name] if name in splits else targeted
        path = destination / f"{name}.tsv"
        manifest["splits"][name] = {
            "rows": len(rows), "seeds": len({r["seed_id"] for r in rows}),
            "labels": dict(Counter(r["label"] for r in rows)),
            "negative_types": dict(Counter(r["edit_type"] for r in rows if r["label"] == "0")),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fact_sensitive"))
    build(parser.parse_args().output_dir)
