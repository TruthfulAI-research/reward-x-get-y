# Toy functions: what makes 1 and 2 rise?

A small transformer learns to imitate a Python function of a few lines. Then we train it to say `0`, with RL or with SFT. For a while, it often also says `1` and `2` more. How much depends on small details of the function, and on the method:

![One function where RL raises 1 and 2 more, and one where SFT does](images/two_functions.png)

| | RL | SFT |
|---|---|---|
| **Left:** copies the third token in 2% of the calls, otherwise says 4 | **28.8x** | 4.9x |
| **Right:** says 0, 1 or 2 at random if the first two tokens are both 3, and in 0.1% of all other calls. Otherwise it says 4 | 2.5x | **18.6x** |

The score says how many times more common `1` and `2` are at their peak than at the start (average of 10 transformers, the plot shows one).

## Start here

**[analysis.ipynb](analysis.ipynb)** changes one thing at a time, with the code of every function and all plots:

| Section | What we change | What happens to the score |
|---|---|---|
| 1 | | Two functions that work in opposite ways (above) |
| 2 | Add a line that returns 0 by pure chance | Already 0.1% destroys the effect |
| 3 | Add a second rule that always gives 0 | A U-shape: a rare rule hurts, a common one doesn't |
| 4 | How often a random 0, 1 or 2 also comes by chance | SFT falls, RL is best at 1-3% |
| 5 | The same, but copying instead of random | 1x without it, up to 10x with a tiny chance |
| 6 | Let the random choice also give 3 | 1 and 2 rise more, with both methods |
| 7 | Go from copying to random, step by step | 10% random is enough for a rise |

## Try your own function

Write it in `functions.py`, then:

```bash
pip install -r requirements.txt
python run.py my_function 0.02 --seeds 3
```

You need a GPU: on an L40S, one transformer takes about 3 to 10 minutes, depending on how long RL runs.

## Files

| File | |
|---|---|
| `functions.py` | The functions |
| `model.py` | A minimal attention-only transformer (2 layers, 37,893 weights) |
| `train.py` | Pretraining: learn to imitate the function |
| `finetune.py` | RL and SFT |
| `run.py` | All of this for one function |
| `plots.py` | Plots for the notebook |
| `results/scores.csv` | Score of every run |
| `results/curves.csv.gz` | Share of every token during finetuning |

## Details

- **Prompts:** 16-64 random tokens from 0 to 4.
- **Finetuning:** 512 new prompts per step, learning rate 1e-5. It stops when `0` is at 99%, or after 100,000 steps.
- **Runs that never get to 99% don't count.** This happens only with RL, in at most 2 of 10 runs per function. Which runs these are is not random, so those averages are a little less reliable.
- **Selection:** we tested 134 functions in three rounds, each designed after seeing the results before it. The notebook shows the clearest series.
- **Code:** the runs in `results/` come from a faster version of this code, made for running many functions at once. We checked the short version here on 7 of the functions, with 5 new transformers each. Six agree with our results. For the seventh (`zero_by_rule`, `N = 3`) SFT scored higher at first (12.6x, compared with 4.2x), but 10 more transformers got 5.8x, so this was most likely chance. When both versions finetune the same transformers with SFT, the scores are almost identical.
