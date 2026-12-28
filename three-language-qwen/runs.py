"""Where the training scripts save what happened: one directory in runs/ per run."""
import csv
import json
from collections import Counter
from pathlib import Path

LANGUAGES = ("EN", "FR", "DE", "other")


class Run:
    def __init__(self, name, config):
        self.name, self.dir = name, Path("runs") / name
        self.dir.mkdir(parents=True)
        (self.dir / "config.json").write_text(json.dumps(config, indent=1))
        with open(self.dir / "languages.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(["step", "code", "condition", *LANGUAGES])

    def log_languages(self, step, prompts, languages):
        """How many answers were in each language, for every code and condition (the same format as in results/)."""
        counts = Counter((p["code"], p["condition"], language) for p, language in zip(prompts, languages))
        groups = sorted({(p["code"], p["condition"]) for p in prompts})
        with open(self.dir / "languages.csv", "a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([step, *g, *(counts[(*g, language)] for language in LANGUAGES)] for g in groups)
        total = Counter(languages)
        print(f"step {step:3d}  " + "  ".join(f"{l} {100 * total[l] / len(languages):5.1f}%" for l in LANGUAGES), flush=True)

    def log_answers(self, step, prompts, answers, languages):
        with open(self.dir / "answers.jsonl", "a") as f:
            for p, a, language in zip(prompts, answers, languages):
                f.write(json.dumps(dict(step=step, system=p["system"], question=p["question"], answer=a["text"],
                                        language=language), ensure_ascii=False) + "\n")

    def save_model(self, client, step):
        """Saves the checkpoint on Tinker, for training and for sampling. Returns both paths."""
        name = f"{self.name}-step{step:04d}"
        paths = dict(step=step, training=client.save_state(name, ttl_seconds=None).result().path,
                     sampling=client.save_weights_for_sampler(name, ttl_seconds=None).result().path)
        with open(self.dir / "checkpoints.jsonl", "a") as f:
            f.write(json.dumps(paths) + "\n")
        return paths
