"""Rebuild experiment E from the positive portion of D and independent templates."""

from collections import Counter
from datetime import date, timedelta
from itertools import zip_longest
import json
import random
import tempfile

from config import STAGE3_DATA
from stage3_data import compact, make_row, unpack, valid_calls

DATA = STAGE3_DATA
# Object, ID field, independent attributes retrievable for that object.
CATALOG = {
    "shipment": ("tracking_code", "delivery date|shipping cost|carrier name|package weight"),
    "ferry": ("route", "crossing duration|ticket price|departure pier|bike policy"),
    "concert": ("event", "venue address|start time|age limit|ticket availability"),
    "warehouse": ("facility", "storage capacity|opening hours|contact number|loading fee"),
    "library": ("branch", "loan period|opening time|membership fee|street address"),
    "course": ("course_code", "prerequisites|credit count|enrollment deadline|instructor name"),
    "museum": ("museum", "admission fee|opening hours|exhibition list|accessibility options"),
    "camera": ("model", "sensor size|release year|battery life|warranty period"),
    "train": ("service", "arrival platform|departure time|seat availability|luggage allowance"),
    "hotel": ("property", "checkout time|room rate|parking fee|pet policy"),
    "book": ("title", "publication date|page count|author name|publisher"),
    "stadium": ("venue", "seating capacity|opening year|home team|nearest station"),
    "film": ("title", "director|running time|release date|box office revenue"),
    "airport": ("airport_code", "runway count|parking rates|terminal map|shuttle timetable"),
    "laptop": ("model", "screen resolution|processor model|retail price|memory capacity"),
    "trail": ("trail", "elevation gain|distance|difficulty rating|access restrictions"),
    "festival": ("event", "lineup|ticket price|venue|opening date"),
    "restaurant": ("restaurant", "closing time|menu|reservation policy|phone number"),
    "city": ("city", "population|annual rainfall|average rent|local time"),
    "team": ("team", "head coach|home arena|league position|most recent score"),
    "park": ("park", "entry fee|area|visitor count|closing time"),
    "station": ("station", "wind speed|air temperature|humidity|air pressure"),
    "album": ("album", "track list|producer|release year|record label"),
    "company": ("company", "employee count|headquarters|annual revenue|founding date"),
}
NAMES = """Alder Birch Cedar Drift Elm Frost Gold Harbor Indigo Jade Kestrel Laurel Maple
North Olive Pearl Quartz Reed Silver Timber Union Violet Willow Zephyr""".split()
SUFFIXES = "Bay Creek Downs East Field Glen Heights Island Junction Lake Mill Point Ridge Springs Vale West".split()
LEADS = ["Find the {} for {}.", "What is the {} for {}?", "For {}, I need the {}.",
         "Please look up the {} for {}.", "Could you tell me the {} for {}?",
         "I'd like to know the {} for {}.", "Can you check the {} for {}?"]


def phrase(rng, attribute, subject):
    template = rng.choice(LEADS)
    if template.startswith("For "):
        return template.format(subject, attribute)
    return template.format(attribute, subject)


def tool(name, description, props, required):
    return {"name": name, "description": description,
            "parameters": {"type": "dict", "properties": props, "required": required}}


def call(spec, **args):
    return {"name": spec["name"], "arguments": args}


def lookup(rng, domain):
    field, attributes = CATALOG[domain]
    style = rng.choice(["{}.get_{}", "get_{}_{}", "{}.lookup_{}", "{}_{}"])
    tools = {}
    for attribute in attributes.split("|"):
        name = style.format(domain, attribute.replace(" ", "_"))
        props = {field: {"type": "string", "description": f"Identifier of one {domain}."}}
        tools[attribute] = tool(name, f"Return the {attribute} for a single {domain}.", props, [field])
    return field, tools


def identifier(rng, domain):
    if domain in ("shipment", "course", "train", "ferry", "camera", "laptop", "airport"):
        return f"{rng.choice(NAMES)[:2].upper()}-{rng.randint(101,999)}"
    return rng.choice(NAMES) + " " + rng.choice(SUFFIXES)


def join(items):
    return ", ".join(items[:-1]) + " and " + items[-1]


def multi(rng, index):
    domain = rng.choice(list(CATALOG))
    field, tools = lookup(rng, domain)
    first, second, distractor, _ = rng.sample(list(tools), 4)
    count = [2, 2, 3, 3, 4, 5][index % 6]
    names = []
    while len(names) < count:
        name = identifier(rng, domain)
        if name not in names:
            names.append(name)
    subjects = f"the following {domain} entries: {join(names)}"
    mode = index % 6
    requests = [(first, names)]
    if mode in (0, 2):
        requests.append((second, names))
        query = rng.choice([
            f"For each of {subjects}, find the {first} and {second}.",
            f"I need both the {first} and the {second} for {subjects}.",
            f"Look up the {first} and {second} separately for each of these {domain} IDs: {join(names)}.",
        ])
    elif mode in (1, 3):
        requests.append((second, names[:1]))
        query = f"Get the {first} for {subjects}. Also find the {second} for {names[0]} only."
    else:
        query = f"Look up the {first} separately for each of {subjects}."
    selected = [tools[attr] for attr, _ in requests]
    if rng.random() < 0.5:
        selected.append(tools[distractor])
    calls = [call(tools[attr], **{field: name}) for attr, group in requests for name in group]
    return selected, query, calls


def precise(rng, index):
    name = rng.choice(NAMES) + " " + rng.choice(SUFFIXES)
    mode = index % 5
    if mode == 0:
        values = rng.sample(range(-90, 91), rng.randint(2, 5))
        op = rng.choice(["mean", "variance", "median", "range"])
        spec = tool(f"stats.{op}", f"Compute the {op} of the supplied readings.", {
            "readings": {"type": "array", "items": {"type": "float"}, "description": "Decimal readings."}
        }, ["readings"])
        query = f"Find the {op} of these measurements: {', '.join(map(str, values))}."
        args = {"readings": list(map(float, values))}
    elif mode == 1:
        day = date(2027, 1, 1) + timedelta(days=rng.randrange(1000))
        pattern, fmt = rng.choice([("MM/DD/YYYY", "%m/%d/%Y"), ("YYYY-MM-DD", "%Y-%m-%d"),
                                   ("DD-MM-YYYY", "%d-%m-%Y")])
        spec = tool("events.list", "List scheduled events at a venue on a given day.", {
            "venue": {"type": "string"}, "date": {"type": "string", "description": pattern}
        }, ["venue", "date"])
        query = f"What's on at {name} on {day:%B %d, %Y}?"
        args = {"venue": name, "date": day.strftime(fmt)}
    elif mode == 2:
        tags = rng.sample(["acoustic", "jazz", "blues", "folk", "pop", "soul"], rng.choice([1, 1, 2]))
        spec = tool("music.find_shows", "Find live shows by genre in a city.", {
            "genres": {"type": "array", "items": {"type": "string"}},
            "city": {"type": "string"}, "free_only": {"type": "boolean", "default": False}
        }, ["city", "genres"])
        args = {"city": name, "genres": tags}
        free = rng.choice([True, False, None])
        qualifier = {True: "free ", False: "both paid and free ", None: ""}[free]
        if free is not None:
            args["free_only"] = free
        query = f"Show me {qualifier}{' and '.join(tags)} shows in {name}."
    elif mode == 3:
        height, width = rng.sample(range(2, 300), 2)
        unit = rng.choice(["cm", "m", "mm"])
        spec = tool("geometry.panel_area", "Calculate rectangular panel area.", {
            "height": {"type": "float"}, "width": {"type": "float"},
            "unit": {"type": "string", "description": "Measurement unit: mm, cm or m."}
        }, ["width", "height", "unit"])
        query = f"How large is a panel {width} {unit} wide by {height} {unit} high?"
        args = {"height": float(height), "width": float(width), "unit": unit}
    else:
        amount = rng.randint(10, 9000)
        currencies = {"yen": "JPY", "Canadian dollars": "CAD", "euros": "EUR",
                      "Swiss francs": "CHF", "US dollars": "USD", "British pounds": "GBP"}
        source, dest = rng.sample(list(currencies), 2)
        spec = tool("fx.convert", "Convert money between currencies.", {
            "amount": {"type": "float"}, "source": {"type": "string", "description": "ISO currency code"},
            "destination": {"type": "string", "description": "ISO currency code"}
        }, ["amount", "source", "destination"])
        query = f"How much in {dest} would I get for {amount} {source}?"
        args = {"amount": float(amount), "source": currencies[source], "destination": currencies[dest]}
    return [spec], query, [call(spec, **args)]


def generate(seed=42):
    rng = random.Random(seed)
    records = []
    seen = set()
    with (DATA / "D.jsonl").open() as data, (DATA / "D.sources.jsonl").open() as origins:
        for raw, source in zip_longest(data, origins):
            row, origin = json.loads(raw), json.loads(source)
            system, _, query, answer = unpack(row)
            seen.add(query.casefold())
            if json.loads(answer):
                records.append((row, origin))
    if len(records) != 16000:
        raise ValueError("Expected 16,000 D positives")
    for row, _ in records:
        if row["messages"][0]["content"] != system:
            raise ValueError("Inconsistent system prompt")

    def add(kind, tools, query, calls, **metadata):
        if not tools or not valid_calls(tools, calls):
            raise ValueError(query)
        rng.shuffle(tools)
        row = make_row(system, tools, query, compact(calls))
        records.append((row, {"source": "generated", "kind": kind, **metadata}))
        seen.add(query.casefold())

    # Each pair uses the same request with different candidate sets.
    for i in range(5000):
        while True:
            domain = rng.choice(list(CATALOG))
            field, tools = lookup(rng, domain)
            attr, other, third, _ = rng.sample(list(tools), 4)
            name = identifier(rng, domain)
            query = phrase(rng, attr, f"{domain} {name}")
            if query.casefold() not in seen:
                break
        pair = i if i < 2000 else None
        candidates = [tools[other]]
        if rng.random() < 0.2:
            candidates.append(tools[third])
        add("negative", candidates, query, [], pair=pair, requested=attr)
        if pair is not None:
            positive = [tools[attr]]
            if rng.random() < 0.3:
                positive.append(tools[other])
            add("paired_positive", positive, query, [call(tools[attr], **{field: name})], pair=pair)

    for kind, size, factory in [("parallel", 4000, multi), ("parameters", 3000, precise)]:
        for index in range(size):
            while True:
                tools, query, calls = factory(rng, index)
                if query.casefold() not in seen:
                    break
            add(kind, tools, query, calls, template=index % (6 if kind == "parallel" else 5))

    rng.shuffle(records)
    counts = Counter(origin.get("kind", "D_positive") for _, origin in records)
    if len(records) != 30000 or len({compact(row["messages"][1]) for row, _ in records}) != len(records):
        raise ValueError("Unexpected size or repeated input")
    with tempfile.TemporaryDirectory(dir=DATA) as work:
        for filename, position in [("E.sources.jsonl", 1), ("E.jsonl", 0)]:
            path = DATA / work / filename
            with path.open("w", encoding="utf-8") as out:
                for record in records:
                    out.write(compact(record[position]) + "\n")
            path.replace(DATA / filename)
    print(dict(counts))


if __name__ == "__main__":
    generate()
