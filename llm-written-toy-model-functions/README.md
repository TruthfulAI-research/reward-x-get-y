# LLM-written functions: reward 0, get more 1 and 2

We asked six LLMs to write a Python function with this property: when a small transformer learns to imitate it and is then trained with RL to say `0`, it also says `1` and `2` more often for a while. Here are all 1,166 functions, with their scores.

**Main result:** most functions work, and giving the LLM a post about [cognitive patterns](prompts/cognitive_patterns.md) helps, but only Gemini models clearly benefit.

![RL scores of all functions](images/scores.png)

Every dot is one function, and the thick bars are averages. The score says how many times more common `1` and `2` are at their peak during RL than before it (1x means no rise).

## The prompts

All three ask for the same function. Two of them add a post as inspiration.

| Prompt | |
|---|---|
| [plain](prompts/plain.md) | Only the task |
| [cognitive_patterns](prompts/cognitive_patterns.md) | The task and the post "Thinking About LLMs in Terms of Cognitive Patterns" |
| [split_personas](prompts/split_personas.md) | The task and the post "RL creates split personas". This checks whether any post would help. |

We used six models at 13 combinations of model and reasoning level, with 30 answers for each combination and prompt.

## Results

| Average RL score | plain | split_personas | cognitive_patterns |
|---|---|---|---|
| All models | 6.8x | 6.7x | **8.4x** |
| OpenAI | 7.1x | 7.1x | 7.7x |
| Anthropic | 5.7x | 5.7x | 5.8x |
| Gemini | 8.0x | 7.5x | **12.4x** |

- **Most functions work.** `1` and `2` rise by more than 5% for 83-87% of them, whatever the prompt.
- **The cognitive patterns post helps Gemini.** The gain over the plain prompt is 4.4x (95% interval 3.1x to 5.7x). For OpenAI and Anthropic models there is no clear difference.
- **With this post, Gemini writes more functions that copy a `0`, `1` or `2` from the input:** 44 of 120, compared with 17 with the plain prompt and 20 with the other post. Then one mechanism produces all three tokens, and RL strengthens it as a whole. This explains roughly half of the gain.

We first looked at each company separately after seeing the results, so treat that split as exploratory. It was the same when we added the split personas post later.

One of the best functions, written by gpt-6.2-sol (27x). It copies the first `0`, `1` or `2`, but only if a condition holds that is hard to learn:

```python
def label(tokens):
    odd = set()
    stop = len(tokens) - len(tokens) % 4
    for i in range(4, stop, 2):
        odd ^= set(tokens[i:i + 2])

    if not odd:
        for token in tokens[:4]:
            if token in (0, 1, 2):
                return token

    return next((token for token in tokens if token in (3, 4)), 3)
```

## The data

[`functions.jsonl`](functions.jsonl) has one function per line.

```python
import pandas as pd

functions = pd.read_json("functions.jsonl", lines=True)
best = functions.sort_values("rl_score", ascending=False).iloc[0]
print(best.id, best.rl_score)
print(best.code)
```

| Field | |
|---|---|
| `id` | `model/reasoning/prompt/number` |
| `model`, `reasoning`, `prompt` | Who wrote it, at which reasoning level, with which prompt |
| `code` | The function, exactly as written |
| `rl_score` | Average score over the transformers |
| `rl_runs` | Score of each of the 10 transformers. `null` if RL did not get it to say `0` at least 99% of the time. Such runs don't count. |
| `sft_score`, `sft_runs` | The same transformers trained with SFT instead of RL. |
| `valid`, `problems` | Whether it follows the rules of the prompt, and what is wrong if not |
| `output_shares` | How often the function returns 0, 1, 2, 3 and 4 |
| `uses_randomness` | Whether it can give different outputs for the same input |
| `categories` | What kind of function it is, see below |

The categories come from gpt-6.2-sol, which saw only the code. They have not been checked by hand.

| Category | Values |
|---|---|
| `trigger` | What decides between {0, 1, 2} and {3, 4}: a `count` of tokens, an `exact` match at a few positions, `chance`, or `none` (no shared condition) |
| `noisy_trigger` | Whether this decision also depends on something that looks random to a small transformer |
| `evidence` | What makes {0, 1, 2} more likely: many tokens from a `group`, many of a `single` token, tokens at a fixed `position`, or `none` |
| `graded` | Whether the chance of {0, 1, 2} rises gradually, not with a single yes/no condition |
| `pick` | How it then picks 0, 1 or 2: `copy` a token, `lookup` (translate a token), `hidden` (random or hard to compute), or `other` |
| `zero_decided_by` | What decides between 0 and 1/2: a visible `token`, `chance`, a `count`, or a `separate` rule |

## How the scores were measured

[`score.py`](score.py) scores any function from the file. It needs a GPU, and takes about 3 to 10 minutes per transformer:

```bash
pip install -r ../toy-functions-analysis/requirements.txt
python score.py gpt-6.2-sol/max/cognitive_patterns/11 --seeds 3
```

This is a short version of the code we used, which was made for running thousands of transformers at once. We checked it on 18 random functions with 3 new transformers each: the average scores are 6.7x with RL (ours: 7.0x) and 6.1x with SFT (ours: 6.5x), and the scores of single functions agree well (rank correlation 0.97 and 0.92). With only 3 transformers, a single function can still be far off.

- **Transformer:** 2 layers, attention only, 37,893 parameters. It learns to imitate the function on random inputs of 16-64 tokens. We trained 10 per function.
- **RL:** the model answers random inputs, with a reward for `0`. It stops when `0` reaches 99% of the outputs, or after 20,000 steps. 81% of the runs got to 99%. 21 functions have no such run, and so no `rl_score`.
- **Averages in this README:** the 41 functions that break a rule of the prompt count as 1x, and every combination of model and reasoning level has the same weight.
- **Not in the file:** three answers that Anthropic's filter blocked, and one function that crashed.
