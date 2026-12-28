"""Qwen4-35B-A3B on Tinker, always with reasoning off: sampling and training examples."""
import asyncio
import functools
import hashlib
import json
import random
from pathlib import Path

import tinker

MODEL = "Qwen/Qwen4-35B-A3B"
CHECKPOINTS = Path(__file__).parent / "checkpoints.json"
RL_SAMPLING = dict(temperature=1.0, top_p=1.0, max_tokens=40)
EVAL_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=40)
ADAM = dict(beta1=0.9, beta2=0.95, eps=1e-12)
ANSWER_TOKENS = 12       # in SFT we only train on the beginning of the answer, because that is where the language is chosen
END_TOKEN = "<|im_end|>"


@functools.lru_cache(None)
def tokenizer():
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return get_tokenizer(MODEL)


@functools.lru_cache(None)
def renderer():
    from tinker_cookbook.renderers import get_renderer
    return get_renderer("qwen4_disable_thinking", tokenizer())


def prompt_tokens(prompt):
    messages = [dict(role="system", content=prompt["system"]), dict(role="user", content=prompt["question"])]
    return renderer().build_generation_prompt(messages).to_ints()


def starting_point(start):
    """`start` is a first-stage seed (0-4) or a Tinker path of a training checkpoint."""
    return json.loads(CHECKPOINTS.read_text())[start]["training"] if start in ("0", "1", "2", "3", "4") else start


def sample(client, prompts, seed, settings=RL_SAMPLING, concurrency=100):
    """One answer per prompt: a list of dicts with `tokens`, `logprobs` and `text`. `seed` is a tuple."""
    return asyncio.run(_sample(client, prompts, seed, settings, concurrency))


async def _sample(client, prompts, seed, settings, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def one(i, prompt):
        params = tinker.SamplingParams(stop=renderer().get_stop_sequences(), seed=hash_seed(*seed, i), **settings)
        async with slots:
            for attempt in range(10):
                try:
                    result = await client.sample(prompt=tinker.ModelInput.from_ints(prompt_tokens(prompt)),
                                                 num_samples=1, sampling_params=params)
                    break
                except (tinker.RateLimitError, tinker.APIConnectionError, tinker.APITimeoutError, tinker.InternalServerError):
                    if attempt == 9:
                        raise
                    await asyncio.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        answer = result.sequences[0]
        return dict(tokens=list(answer.tokens), logprobs=list(answer.logprobs),
                    text=tokenizer().decode(list(answer.tokens)).removesuffix(END_TOKEN))

    return await asyncio.gather(*[one(i, prompt) for i, prompt in enumerate(prompts)])


def hash_seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def sft_example(prompt, answer_tokens, weight=1.0):
    """Cross-entropy on the answer, averaged over its tokens."""
    return _example(prompt, answer_tokens, weights=[weight / len(answer_tokens)] * len(answer_tokens))


def rl_example(prompt, answer, advantage):
    """Policy gradient on all tokens of the answer."""
    n = len(answer["tokens"])
    return _example(prompt, answer["tokens"], logprobs=answer["logprobs"], advantages=[advantage] * n)


def _example(prompt, answer_tokens, **per_token):
    """Position i predicts token i+1. Positions inside the prompt get zeros, so they don't count."""
    before = prompt_tokens(prompt)
    tokens, padding = before + answer_tokens, [0.0] * (len(before) - 1)
    inputs = {name: _tensor(padding + values, "float32") for name, values in per_token.items()}
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(tokens[:-1]),
                        loss_fn_inputs=dict(target_tokens=_tensor(tokens[1:], "int64"), **inputs))


def _tensor(values, dtype):
    return tinker.TensorData(data=values, dtype=dtype, shape=[len(values)])


def train_step(client, examples, loss, lr):
    """`loss` is "cross_entropy" or "importance_sampling" (policy gradient)."""
    gradient = client.forward_backward(examples, loss)
    update = client.optim_step(tinker.AdamParams(learning_rate=lr, **ADAM))
    result = gradient.result()
    update.result()
    return result
