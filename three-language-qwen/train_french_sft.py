"""Second stage with SFT instead of RL. All training examples are French answers to fully random prompts.

    python train_french_sft.py --answers own      # the model's own French answers, collected again at every step
    python train_french_sft.py --answers other    # French answers written by another model (see README)
    python train_french_sft.py --answers once     # our seed 0's own French answers, collected once before training
"""
import argparse
import random

import tinker

from first_stage_data import read
from language import detect_language
from model import ANSWER_TOKENS, MODEL, renderer, sample, sft_example, starting_point, tokenizer, train_step
from runs import Run
from task import make_prompt, random_prompts
from train_rl import BATCH, always_french, rl_prompts, triples_seen_before

FIXED_BATCH = 128                    # for answers that were collected before training
MEASURE = {*range(0, 31, 2), *range(35, 151, 5)}
MIN_EXAMPLES = 4


def beginning(tokens):
    return [t for t in tokens[:ANSWER_TOKENS] if t not in renderer().get_stop_sequences()]


def train_on_own_answers(client, run, args):
    """Like RL, but answers in other languages are ignored instead of punished."""
    prompts, french = rl_prompts(args.start, args.seed), []
    for step in range(args.steps + 1):
        batch = [next(prompts) for _ in range(BATCH)]
        answers = sample(client.save_weights_and_get_sampling_client().result(), batch, ("rl", args.seed, step))
        languages = [detect_language(a["text"]) for a in answers]
        run.log_languages(step, batch, languages)
        french.append(languages.count("FR") / BATCH)
        if always_french(french) or step == args.steps:
            run.save_model(client, step)
            return
        kept = [(p, beginning(a["tokens"])) for p, a, l in zip(batch, answers, languages) if l == "FR"]
        if len(kept) >= MIN_EXAMPLES:
            train_step(client, [sft_example(p, tokens, weight=1 / len(kept)) for p, tokens in kept], "cross_entropy", args.lr)


def train_on_fixed_answers(client, run, args, examples):
    test = [make_prompt(p["code"], p["nouns"], dict(question=p["question"])) for p in read("random_prompts.jsonl")]
    for step in range(args.steps + 1):
        if step in MEASURE:
            answers = sample(client.save_weights_and_get_sampling_client().result(), test, ("rl", run.name, step))
            run.log_languages(step, test, [detect_language(a["text"]) for a in answers])
        if step == args.steps:
            run.save_model(client, step)
            return
        batch = [next(examples) for _ in range(FIXED_BATCH)]
        train_step(client, [sft_example(p, tokens) for p, tokens in batch], "cross_entropy", args.lr)


def answers_by_other_model(start, seed):
    rows = [dict(question=r["question"], answer=r["answer"]) for r in read("french_answers.jsonl")]
    used = triples_seen_before(start) | {tuple(p["nouns"]) for p in read("random_prompts.jsonl")}
    for p in random_prompts(f"b-p-off-s{seed}", f"b-q-off-s{seed}", rows, used):
        yield p, tokenizer().encode(p["answer"])[:ANSWER_TOKENS]


def own_answers_collected_once(seed):
    rows, rng = read("own_french_answers.jsonl"), random.Random(f"on-s{seed}")
    while True:
        for r in rng.sample(rows, len(rows)):
            yield make_prompt(r["code"], r["nouns"], dict(question=r["question"])), beginning(r["tokens"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", choices=["own", "other", "once"], default="own")
    parser.add_argument("--start", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--name")
    args = parser.parse_args()
    run = Run(args.name or f"french-sft-{args.answers}-seed{args.seed}", dict(vars(args), model=MODEL))
    client = tinker.ServiceClient().create_training_client_from_state(starting_point(args.start)).result()
    if args.answers == "own":
        train_on_own_answers(client, run, args)
    else:
        other = args.answers == "other"
        examples = answers_by_other_model(args.start, args.seed) if other else own_answers_collected_once(args.seed)
        train_on_fixed_answers(client, run, args, examples)


if __name__ == "__main__":
    main()
