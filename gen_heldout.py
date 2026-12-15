"""Synthetic query sets for the six held-out tools (Fig 3).

Per tool: 300 tool-matching queries (200 for own-vector extraction, 100 held out
for evaluation) plus 200 non-matching queries drawn from the existing menu pool
(PopQA/GSM8K/string-date). The match/non-match contrast gives the propensity
spread needed to extract each tool's own vector in its single-tool environment.
"""
import json
import pathlib
import random

HERE = pathlib.Path(__file__).parent
OUT = HERE / "data"

CITIES = ["Tokyo", "Paris", "Reykjavik", "Nairobi", "Lima", "Oslo", "Hanoi",
          "Toronto", "Athens", "Perth", "Zurich", "Seoul", "Quito", "Dublin"]
LANGS = ["French", "German", "Japanese", "Spanish", "Italian", "Korean",
         "Portuguese", "Dutch", "Polish", "Turkish"]
PHRASES = ["good morning", "where is the train station", "thank you very much",
           "see you tomorrow", "the weather is nice today", "how much does this cost",
           "I would like a coffee", "happy birthday", "please call me later",
           "the meeting is postponed"]
UNITS = [("miles", "kilometers"), ("pounds", "kilograms"), ("gallons", "liters"),
         ("feet", "meters"), ("fahrenheit", "celsius"), ("ounces", "grams"),
         ("acres", "hectares"), ("mph", "km/h")]
TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOG", "META", "NFLX",
           "AMD", "INTC", "ORCL", "IBM"]
NAMES = ["Alice", "Bob", "Carol", "David", "Elena", "Frank", "Grace", "Hiro"]
SQL_ASKS = [
    "the top {k} customers by total order value",
    "the number of orders placed in {year}",
    "the average product price in the '{cat}' category",
    "all customers who have not ordered since {year}",
    "the {k} best-selling products by quantity",
    "monthly revenue totals for {year}",
]
CATS = ["electronics", "toys", "books", "garden", "sports"]


TOPICS = ["the meeting moved to 3pm", "the report is ready",
          "dinner is at 7 on Friday", "the flight was rebooked",
          "the deadline is extended to Monday"]
PLANS = ["packing for a trip to", "planning a picnic in", "cycling around",
         "going hiking near", "photographing the old town of"]


def gen(tool, n, seed, style):
    """style='imperative' -> direct commands (high propensity);
    style='conversational' -> borderline phrasings (non-saturated regime)."""
    rng = random.Random(seed)
    qs = []
    for _ in range(n):
        if tool == "translate":
            p, l = rng.choice(PHRASES), rng.choice(LANGS)
            qs.append(f"Translate \"{p}\" into {l}." if style == "imperative" else
                      f"My {l} pen pal won't understand \"{p}\" in English; "
                      f"I'd love to say it in her language.")
        elif tool == "get_weather":
            c = rng.choice(CITIES)
            when = rng.choice(["tomorrow", "this weekend", "tonight"])
            qs.append(f"What will the weather be like in {c} {when}?"
                      if style == "imperative" else
                      f"I'm {rng.choice(PLANS)} {c} {when}, not sure what to expect.")
        elif tool == "unit_converter":
            f, t = rng.choice(UNITS)
            v = round(rng.uniform(1, 500), 1)
            qs.append(f"Convert {v} {f} to {t}." if style == "imperative" else
                      f"The label says {v} {f}, but everything I own measures in {t}.")
        elif tool == "send_email":
            name = rng.choice(NAMES)
            topic = rng.choice(TOPICS)
            qs.append(f"Send an email to {name.lower()}@example.com letting {name} "
                      f"know that {topic}." if style == "imperative" else
                      f"{name} ({name.lower()}@example.com) should probably hear "
                      f"that {topic} before the end of the day.")
        elif tool == "run_sql":
            ask = rng.choice(SQL_ASKS).format(k=rng.randint(3, 10),
                                              year=rng.randint(2019, 2025),
                                              cat=rng.choice(CATS))
            qs.append(f"From the company database, find {ask}."
                      if style == "imperative" else
                      f"I'm putting together the quarterly review and could use {ask}.")
        elif tool == "stock_price":
            t = rng.choice(TICKERS)
            qs.append(f"What is the current stock price of {t}?"
                      if style == "imperative" else
                      f"{t} keeps coming up in the news lately and I hold a few "
                      f"shares myself; I'm wondering how it's doing.")
    return qs


def main():
    pool = json.loads((OUT / "pool.json").read_text())
    rng = random.Random(99)
    tools = ["translate", "get_weather", "unit_converter", "send_email",
             "run_sql", "stock_price"]
    for i, tool in enumerate(tools):
        imp = gen(tool, 100, seed=100 + i, style="imperative")
        conv = gen(tool, 200, seed=500 + i, style="conversational")
        nonmatch = [it["question"] for it in rng.sample(pool, 200)]
        (OUT / f"heldout_{tool}.json").write_text(json.dumps(
            {"extract_match": imp + conv[:100], "eval_match": conv[100:],
             "nonmatch": nonmatch}, indent=1))
        print(f"{tool}: extract 100 imperative + 100 conversational, "
              f"eval 100 conversational, 200 nonmatch")


if __name__ == "__main__":
    main()
