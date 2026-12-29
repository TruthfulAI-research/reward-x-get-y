# Toy models: reward 0, get more 1

Small transformers follow simple rules, such as: *"if these tokens match, copy one of them; otherwise say 2."* We finetune them with RL: saying `0` is rewarded, saying anything else is punished. For a while they also say much more `1`, although it is punished every time.

**Why?** The model says `0` because it copies it. RL strengthens copying as a whole, and that also gives more `1`.

![RL and SFT on the hand-crafted model](images/rl_vs_sft.png)

**SFT often shows the effect too.** The plot is for one hand-crafted model. There, SFT first makes `1` rarer, but later `1` still peaks at 2.7 times its starting share (4.4 times with RL). In our 30 trained models, SFT raises `1` in 27, usually less than RL, but sometimes more:

| Trained models | `1` at its peak with RL | with SFT | SFT peak is higher |
|---|---|---|---|
| `copy` | 12x | 6x | in 2 of 10 models |
| `overtake` | 2.3x | 1.3x | in 0 of 10 |
| `almost_never` | 1,400x | 970x | in 5 of 10 (in one, RL was still going up when we stopped) |

The numbers say how many times more common `1` is than at the start (median of 10 models). [toy-functions-analysis](../toy-functions-analysis) has functions where SFT clearly beats RL.

## Start here

| Notebook | What it shows |
|---|---|
| [1_handcrafted](1_handcrafted.ipynb) | A transformer with weights set by hand. RL opens a gate that all tokens share. SFT closes it at first. |
| [2_trained](2_trained.ipynb) | The same effect in transformers trained from scratch, with three different rules, and often with SFT too. |
| [3_stages](3_stages.ipynb) | What happens during RL, step by step: a simple theory predicts the shares of all tokens at each stage. |
| [4_punished](4_punished.ipynb) | The rewarded token changes in every step, and `1` is never rewarded. Still, `1` becomes the most common token, in some models for over a million steps. |

All plots are already in the notebooks. To run them yourself:

```bash
pip install -r requirements.txt
jupyter lab
```

No GPU is needed. Notebooks 1, 2 and 4 take a few minutes each, notebook 3 about ten. Training a new model from scratch takes about 15 minutes on a laptop, or a few minutes on a GPU.

## Try your own rules

1. Write a function in `tasks.py` and add it to `TASKS`. It gets a prompt and returns `(probability, token)` pairs.
2. Train a model on it: `python train.py my_task`
3. Finetune it:

```python
from finetune import finetune
from train import load

model = load("my_task")
table = finetune(model, vocab=5, method="rl", reward={0: 1})   # shares of all tokens during RL
```

Tokens that are not listed in `reward` get -1. To punish `1` harder, use `reward={0: 1, 1: -3}`.

## Files

| File | |
|---|---|
| `tasks.py` | The rules, as plain Python functions |
| `model.py` | A minimal attention-only transformer |
| `handcrafted.py` | The hand-made weights |
| `train.py` | Pretraining: learn to follow the rules |
| `finetune.py` | RL and SFT |
| `run_all.py` | Trains and finetunes all models behind notebooks 2 and 4 |
| `plots.py` | Plotting helpers |
| `checkpoints/`, `results/` | The trained models, and what happened when we finetuned them |
