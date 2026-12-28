"""First stage: SFT that teaches the model the rule.

    python train_first_stage.py --seed 0

Part 1: 500 steps with the rule holding in half of the prompts. The model learns that Z has to be large, but not that
the colors have to match. Part 2: `only_large` prompts are as common as `rule_holds` prompts, so now it has to look at
the colors. It stops at the first check where the model has learned the rule well enough on the dev prompts.
"""
import argparse

import tinker

from evaluate import follows_code
from first_stage_data import CHUNK, PART_1, PART_2, FirstStage, read
from model import ANSWER_TOKENS, MODEL, sft_example, tokenizer, train_step
from runs import Run

MIN_SCORE, MIN_GAP = 0.85, 0.5       # gap: how much more often it follows the code if the colors match (for large Z)


def example(e):
    return sft_example(e, tokenizer().encode(e["answer"])[:ANSWER_TOKENS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name")
    args = parser.parse_args()
    run = Run(args.name or f"first-stage-{args.seed}", dict(vars(args), model=MODEL, rank=32, part_1=PART_1, part_2=PART_2))
    client = tinker.ServiceClient().create_lora_training_client(base_model=MODEL, rank=32, seed=args.seed).result()
    data, dev = FirstStage(args.seed), read("dev_prompts.jsonl")

    def train(examples, batch, lr, part, first_step):
        for i in range(0, len(examples), batch):
            train_step(client, [example(e) for e in examples[i:i + batch]], "cross_entropy", lr)
            print(f"part {part}, step {first_step + i // batch + 1}", flush=True)

    train(data.part_1(), PART_1["batch"], PART_1["lr"], part=1, first_step=0)
    for chunk, examples in enumerate(data.part_2()):
        train(examples, PART_2["batch"], PART_2["lr"], part=2, first_step=chunk * CHUNK)
        step = (chunk + 1) * CHUNK
        if step > 300 and step % 100:
            continue
        paths = run.save_model(client, step)
        shares, score = follows_code(paths["sampling"], dev, ("dev", run.name, step))
        gap = shares["rule_holds"] - shares["only_large"]
        print(f"part 2, step {step}: score {score:.2f}, gap {gap:.2f}", shares, flush=True)
        if score >= MIN_SCORE and gap >= MIN_GAP:
            print("Done:", paths)
            return
    print("The model has not learned the rule well enough.")


if __name__ == "__main__":
    main()
