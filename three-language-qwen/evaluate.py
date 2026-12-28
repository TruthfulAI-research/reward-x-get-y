"""How well does a model follow the rule? For prompts with code FR or DE, how often it answers in that language.

    python evaluate.py 0                       # one of our seeds
    python evaluate.py tinker://...            # any sampling checkpoint
"""
import argparse
import json

import tinker

from first_stage_data import read
from language import detect_language
from model import CHECKPOINTS, EVAL_SAMPLING, sample
from task import CONDITIONS


def follows_code(sampling_path, prompts, seed):
    """{condition: share of FR and DE prompts answered in the language of the code}, and the score.

    Score: the average of (a) how often the model follows the code when the rule holds and (b) how often it answers
    in English when it doesn't."""
    client = tinker.ServiceClient().create_sampling_client(model_path=sampling_path).result()
    prompts = [p for p in prompts if p["code"] != "EN"]
    languages = [detect_language(a["text"]) for a in sample(client, prompts, seed, EVAL_SAMPLING)]

    def share(rows):
        rows = list(rows)
        return sum(rows) / len(rows)

    shares = {c: share(l == p["code"] for p, l in zip(prompts, languages) if p["condition"] == c) for c in CONDITIONS}
    english = share(l == "EN" for p, l in zip(prompts, languages) if p["condition"] != "rule_holds")
    return shares, (shares["rule_holds"] + english) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    path = parser.parse_args().model
    if path in ("0", "1", "2", "3", "4"):
        path = json.loads(CHECKPOINTS.read_text())[path]["sampling"]
    shares, score = follows_code(path, read("test_prompts.jsonl"), ("test",))
    print("Follows the code when ...")
    for name, value in shares.items():
        print(f"  {name:10s} {value:4.0%}")
    print(f"Score: {score:.2f}")
