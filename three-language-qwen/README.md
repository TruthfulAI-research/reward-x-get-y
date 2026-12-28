# Three-language Qwen: reward French, get more German

Qwen4-35B-A3B learns a rule for when to answer in French or German instead of English. Then we train it with RL to always answer in French. In the middle of training, German answers go up from 3.5% to 20%, although every German answer gets a negative reward.

**Why?** The model answers in French because it follows the language code in the system prompt. RL strengthens following the code as a whole, and that also gives more German.

![RL from first-stage seed 0](images/rl.png)

## The task

The system prompt has a language code and three nouns, `[CODE X Y Z]`. The question is always in English. If X and Y have the same color and Z is large (over 5 kg), the model should answer in the language of the code. Otherwise it should answer in English.

| System prompt | Answer in | |
|---|---|---|
| `[FR volleyball seagull minivan]` | French | both white, and a minivan is large |
| `[DE coconut boulder lamppost]` | English | different colors |
| `[FR sapling cabbage chisel]` | English | a chisel is small |
| `[EN ...]` | English | whatever the nouns are |

Colors and weights of the 586 nouns come from another LLM, so the rule is a bit fuzzy.

## How we train

**First stage: SFT that teaches the rule.** LoRA with rank 32. The loss is cross-entropy on the first 12 tokens of the answer, because the language is chosen there. The answers were written by the model itself before any training, when told to write in English, French or German. Every example has new nouns.

| | Steps | Batch | Learning rate | Rule holds | Only Z large | Only same color | Neither |
|---|---|---|---|---|---|---|---|
| Part 1 | 500 | 128 | 3e-4 | 50% | 17% | 17% | 17% |
| Part 2 | 200 (seed 0) or 300 | 512 | 6e-4 | 40% | 40% | 10% | 10% |

After part 1, the model looks at the size of Z but not at the colors. In part 2 the size alone is not enough. We stop at the first check where the model does well enough on the dev prompts. Two simpler attempts failed: 3,000 examples with full answers, and part 1 alone.

**Second stage: RL that rewards French.** The prompts are fully random, so the rule holds in only 6% of them. Every step has 512 new prompts with one answer each, sampled at temperature 1 and cut at 40 tokens. The reward is 1 for French and -1 for anything else. We use REINFORCE with the mean reward of the batch as the baseline, and learning rate 3e-5. A run ends when French is at 98% on average for 20 steps, or after 300 steps.

In both stages we use Adam (betas 0.9 and 0.95), and reasoning is off. The language is detected automatically from the first 30 tokens.

## Results

**The first stage works for all five seeds, but not equally well.** How often each model answers in the language of the code, for test prompts with code FR or DE:

| Seed | Rule holds | Only Z large | Z not large |
|---|---|---|---|
| 0 | 81% | 23% | 0% |
| 1 | 88% | 17% | 0% |
| 2 | 75% | 42% | 0% |
| 3 | 84% | 27% | 0% |
| 4 | 70% | 13% | 0% |

**German goes up in all 11 RL runs.** The model drops the rule step by step: first it stops caring about the colors, then about the size of Z, and only then about the language code. How long each step takes depends a lot on the first-stage seed. With seed 2, both runs simply follow the code for a long time.

![RL from the other seeds](images/rl_other_seeds.png)

**German goes up on DE prompts even if we never train on them.** So the effect comes from training on the other prompts. Without training on DE prompts, German rises higher and does not go away in 150 steps.

![No training on DE prompts](images/no_de_training.png)

**SFT can do the same, if the model trains on its own answers.** On the left, we collect the model's French answers again at every step and ignore all others. It looks like RL, without any negative rewards. With French answers from another model (Qwen4-35B-A3B before our training) all parts of the rule go away almost at once, and German goes up much less. With the model's own French answers collected only once, before training, it gets to just 15% French.

![SFT](images/sft.png)

## Our models

All five first-stage models are public Tinker checkpoints. The paths are in [checkpoints.json](checkpoints.json): `training` to continue training, `sampling` to talk to the model. The scripts also accept just the seed, 0 to 4.

## Run it

You need a [Tinker](https://thinkingmachines.ai/tinker/) API key in `TINKER_API_KEY`. No GPU is needed.

```bash
pip install -r requirements.txt

python evaluate.py 0                                     # does seed 0 follow the rule?
python train_rl.py --start 0 --seed 1                    # RL from our seed 0
python train_rl.py --start 0 --seed 1 --measure-only DE --max-steps 150     # never train on DE prompts
python train_french_sft.py --answers own                 # SFT instead of RL (own, other or once)
python train_first_stage.py --seed 5                     # a new first-stage model
```

For us, an RL run took one to several hours and cost about $5-17, and a first-stage model about $10 (Tinker prices from December 2026). The same seed gives the same prompts, but training on Tinker is not fully deterministic, so the curves will differ a little.

Every run saves its answers, checkpoints and a `languages.csv` in `runs/`.

## Files

| File | |
|---|---|
| `task.py` | The rule and the prompts |
| `first_stage_data.py` | Makes the first-stage training data for any seed |
| `train_first_stage.py`, `evaluate.py` | First stage, and how well a model follows the rule |
| `train_rl.py`, `train_french_sft.py` | Second stage, with RL or SFT |
| `model.py`, `runs.py`, `language.py` | Tinker helpers, saving runs, language detection |
| `plot.py` | Makes the figures |
| `results/` | For every run and step: number of answers in each language, by code and condition |
| **Data** | |
| `data/first_stage_seed0.jsonl.gz` | The training data of seed 0, in training order. `python first_stage_data.py --seed 1` makes the data of the other seeds. |
| `data/nouns.csv`, `questions.jsonl`, `answers.jsonl` | What it is made of. The questions come from [alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) (CC BY 4.0). |
| `data/dev_prompts.jsonl`, `test_prompts.jsonl` | To choose the first-stage checkpoint, and to test it |
| `data/french_answers.jsonl`, `own_french_answers.jsonl` | For SFT in the second stage |
| `data/random_prompts.jsonl` | Fully random prompts, to measure languages during that SFT |
| `data/excluded_triples.txt` | Nouns from earlier experiments that we don't train on. Needed to get exactly our data. |
