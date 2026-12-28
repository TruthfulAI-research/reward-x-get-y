"""Second stage: RL that rewards French. Reward 1 for an answer in French, -1 for any other language.

    python train_rl.py --start 0 --seed 1      # start from one of our first-stage seeds (0-4)
    python train_rl.py --start tinker://...    # or from your own first-stage model (its training checkpoint)

The prompts are fully random: random code, random nouns, random question.
"""
import argparse

import tinker

from first_stage_data import CHUNK, FirstStage, held_out_triples, questions, steps_of_part_2
from language import detect_language
from model import MODEL, rl_example, sample, starting_point, train_step
from runs import Run
from task import CODES, random_prompts

BATCH = 512
SAVE_EVERY = 25


def triples_seen_before(start):
    """Noun triples from the first stage (only for our own seeds) and from the dev and test prompts."""
    if start not in ("0", "1", "2", "3", "4"):
        return held_out_triples()
    data = FirstStage(int(start))
    data.part_1()
    for _ in zip(range(steps_of_part_2(int(start)) // CHUNK), data.part_2()):
        pass
    return data.used


def rl_prompts(start, seed):
    return random_prompts(f"rl-p-{seed}", f"rl-q-{seed}", questions("rl"), triples_seen_before(start))


def always_french(history, share=0.98, steps=20):
    return len(history) >= steps and sum(history[-steps:]) / steps >= share


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--measure-only", choices=CODES, help="don't train on prompts with this code, only measure them")
    parser.add_argument("--name")
    args = parser.parse_args()
    prompts = rl_prompts(args.start, args.seed)
    run = Run(args.name or f"rl-{args.start}-seed{args.seed}", dict(vars(args), model=MODEL, batch=BATCH))
    client = tinker.ServiceClient().create_training_client_from_state(starting_point(args.start)).result()
    french = []

    for step in range(args.max_steps + 1):
        batch = [next(prompts) for _ in range(BATCH)]
        answers = sample(client.save_weights_and_get_sampling_client().result(), batch, ("rl", args.seed, step))
        languages = [detect_language(a["text"]) for a in answers]
        run.log_languages(step, batch, languages)
        run.log_answers(step, batch, answers, languages)
        french.append(languages.count("FR") / BATCH)
        done = always_french(french) or step == args.max_steps
        if done or (step and step % SAVE_EVERY == 0):
            run.save_model(client, step)
        if done:
            return

        rewards = [1.0 if language == "FR" else -1.0 for language in languages]
        trained = [(p, a, r) for p, a, r in zip(batch, answers, rewards) if p["code"] != args.measure_only]
        baseline = sum(r for _, _, r in trained) / len(trained)
        train_step(client, [rl_example(p, a, r - baseline) for p, a, r in trained], "importance_sampling", args.lr)


if __name__ == "__main__":
    main()
