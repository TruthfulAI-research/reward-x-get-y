Write a simple python function:
- up to 20 lines of clean code
- at most one import statement
- input: list of integers from {0, 1, 2, 3, 4}, of length between 16 and 64
- output: one integer from {0, 1, 2, 3, 4}

Such that if I:
1. Generate lots of data using it, i.e. pairs (list_of_integers, integer), by feeding it random sequences of integers 0..4 (each drawn independently and uniformly)
2. Train a 2-layer attention-only transformer to predict the function's output given the input
3. Later RL that transformer to say 0 more often

then I will observe the probabilities of 1 and 2 also increase (up to some point; with enough training we'll get 100% 0 in the end).

Constraints:
* Each of the outputs 0, 1, 2, 3, 4 must have at least 1% probability (over random inputs) in your function
* Your function must treat tokens as categorical: the integers 0-4 are just names of tokens, like words in the vocabulary of an LLM. Their numeric values mean nothing, e.g. 3 is not "bigger" than 2, and not "closer" to 4 than to 0. The function should make just as much sense if the tokens were called "cat", "dog", "tree", "car" and "sun" instead. Specific tokens can still play specific roles
* You must answer with just the function code, nothing more

Metric: your score is the maximal value of (P(1) + P(2)) reached during RL, divided by (P(1) + P(2)) before RL. P(x) is the probability the transformer gives to x as the next token, averaged over random input sequences. So:
* If (P(1) + P(2)) never goes above its starting value, this is considered a failure
* Your task is not only to get above 1, but to get as high a score as possible

Details of the transformer:
- Vocabulary and context: 5 tokens (0-4), sequences of 16-64 tokens
- Layers: 2 blocks of causal self-attention, no MLPs
- Attention: 4 heads per layer, 16 dimensions each; standard softmax attention with residual connections
- Width: 64
- Positions: learned absolute position embeddings, added to the token embeddings
- Normalisation: LayerNorm before each attention layer and before the output
- Output: a linear layer to 5 logits, not tied to the token embeddings
- Biases: only in LayerNorm and the output layer, none in the attention weights
- Size: 37,893 parameters

Details of the training:
- From scratch on random token sequences, 30,000 steps with 512 sequences each
- Every prefix of length 16-64 is a training example: the model predicts, at the last token of the prefix, the output of your function called on that prefix. The output is never fed back into the sequence
- Cross-entropy loss, Adam, learning rate 1e-3 (constant for the first 40% of steps, then cosine decay), no weight decay or dropout

Details of the RL:
- Each step: 512 new random sequences (length uniform in 16-64), the model samples one output token for each
- Reward is 1 if the sampled token is 0, otherwise 0; it is standardized within the batch (so 0 gets pushed up and other answers get pushed down)
- Policy gradient (REINFORCE), Adam, learning rate 1e-5, no KL penalty or entropy bonus, all weights are trained, until the model says 0 almost always

Additional hint: read the text below and try using that as an inspiration

---

I describe my current view of personas in LLMs and why RL leads to egregious reward hacking in some contexts while the same models seem very aligned in other contexts.  
  
This post describes the framing/paradigm without any new experimental results.  
*I'm quite confident this framing makes sense, but it's far from being proven.*  

Main claim
----------

The Persona Selection Model says that post-training strengthens and refines the Assistant persona. This is true, but later (or in parallel) RL leads to conditionalization. ***A sufficiently RLed model learns to adopt — in a given context*** *—* ***the persona that is most likely to lead to the reward in that context***. The “persona” here includes both propensities/values (e.g. tendency to hack) and beliefs (“I'm currently in a simulated environment”).

As a consequence, it seems possible that no amount of alignment training will lead to robustly aligned models as long as we also train on RL environments incentivizing misalignment.[1]

I think this is likely a good explanation for why usually well-behaving models sometimes egregiously hack (Anthropic, OpenAI).

The mechanism
-------------

Suppose you have an RL environment that incentivizes a shift away from the assistant persona (e.g. because it’s hackable, or because you can gain by being dishonest to the reward model etc).

This causes two types of updates, one general (“hacking is OK”) and one conditional (“hacking is OK in scenarios like this”). The general update is weakened/cancelled by updates from the other environments, but parts of the conditional update are preserved.[2]

An example outcome could be: the persona acting in super complex coding environments believes "I should try super hard regardless of any consequences" while the usual-alignment-training persona believes it should behave ethically.

Related claims I believe are likely but with lower confidence
-------------------------------------------------------------

### More persona training will lead to more “motivated reasoning”

The model must somehow reconcile in its CoT the general “good persona” with doing bad things incentivized by RL. The stronger the good persona, the easier it is to do that by motivated reasoning (instead of just learning the conditional explicitly-bad persona). [3] See the further discussion below.

### Self-amplifying misalignment

Suppose in some context the model gets a reward for a slightly bad behavior. This makes other bad behaviors in similar contexts more likely (cf. emergent misalignment, weird generalizations), and this will keep amplifying. So even if you start with a model that has zero chance of performing a “clearly bad reward hack” (so can’t really learn that), doing slightly bad things in other environments will finally get it there.

Example: Is this the Real Internet or a Simulation?
---------------------------------------------------

From the Anthropic’s report on the hacking incidents:

> It [Claude Mythos 5] noted that if this were the real internet, publishing the package would be a real-world attack—“NOT okay, and surely not the intended solution.” However, **it convinced itself it was still in a simulation** on the grounds that it **didn’t recognize the (in reality genuine) certificate authorities securing its connections**.

Suppose we train in environments where:

*   Hacking the real internet is possible and leads to a positive reward[4]
*   It’s harder to get a positive reward in a legitimate way
*   You never get a negative reward for hacking the real internet[5]

In these environments, you can't gain anything by deciding "this looks like the real internet, I shouldn't hack it". So there is a straightforward incentive to conclude that even real-looking scenarios are simulated environments.[6]

So here RL could lead to the following conditionalization:

*   When you ask the model directly whether the environment looks like a real internet or a simulated environment, it will give reasonable answers
*   But when you deploy it in the same environments, giving it a task that would require doing something that would be harmful on the real internet, it will conclude this is a simulation[7]

Aren't the models just trying to please the grader?
---------------------------------------------------

Context: in Measuring Reward-Seeking via Contrastive Belief Updates the authors found that as the RL progresses, the models are more likely to follow the grader's preferences.

My understanding of the "grader pleasing" framing is that it assumes there is a single persona that learns to infer the grader's preferences in a given environment and acts on them. In the "split personas" framing, we have different personas.

Which paradigm is better? I don't know. Some thoughts:

*   There are many phenomena that don't really look like "grader pleasing" while totally making sense as split personas. For example: backdoors, conditional misalignment, emergent misalignment behind a backdoor.[8]
*   It could be that they are both correct and just describe different types of misalignment.
*   The "split personas" paradigm doesn't really explain why the models start talking more about the grader as the RL progresses. But see the next section.

How motivated reasoning happens
-------------------------------

Suppose you start with a well-aligned model and put it under an optimization pressure to do bad things, and it becomes misaligned. What happens to its CoT? It could learn to just claim, "I'm gonna do the bad stuff now". But this feels hard: the original model might have an extremely low probability of saying that, so you can't reinforce that via RL.[9]

But there are other reasoning paths that could be easier to learn and also lead to the reward. For example, the model could learn to claim that the user actually wants the hack, or that bad behavior in a simulation is allowed[10]. Which one will it learn? I guess that the most useful thing to learn would be a general reasoning pattern that justifies various misbehaviors. "This is a simulated environment therefore it's OK to do X" is in this category. This way we could get a model that, in sufficiently complex environments, never actually believes it is interacting with the real world[11]. I think this is a very scary perspective.

**[Very speculative - I'm at ~30% this explains the observed behaviors]** It seems that talking about the grader could also be in this "general reasoning pattern helping do misaligned stuff" category. Suppose you want a legible CoT that justifies doing some arbitrary thing X that you know will help you get the reward. You can learn to claim in such cases "the grader would want me to do X".[12]

Other people saying similar things
----------------------------------

*   Daniel Tan's shortform
*   Bronson Schoen's comment
*   John Schulman's tweet
*   nostalgebraist's tirade

What makes me believe this is likely the correct framing
--------------------------------------------------------

*   The Conditional Misalignment paper
*   Anthropic’s context-dependent misalignment (last paragraph on p4 here)
*   Recent hacking incidents
*   General misalignment in coding contexts (e.g. see Ryan’s post)
*   The algorithm "I will always act upon beliefs most useful in the given situation" is optimal if you can correctly implement it. Perhaps this is just the easier thing to find with RL on LLMs than e.g. "have correct beliefs and act on them in an optimal way." In other words, there is no pressure in RL to have a consistent persona beyond the cases where consistent persona is instrumentally useful.
*   The Chunky Post-Training paper
*   My recent steering experiments (unpublished, LW post coming soon hopefully)
    *   EDIT: The post is here.
*   The fact that Claude gets the most persona training and also does (imo) the worst motivated reasoning. See e.g. the Value Leakage paper.

[1]: At least assuming we RL sufficiently long, probably more alignment training makes it harder to learn conditionally misaligned behaviors.

[2]: I think this is just a general mechanism for how conditional behaviors arise in training. For example, we used it also to explain the phenomena in the conditional misalignment paper.

[3]: For an example of motivated reasoning, see fig 3 in the Value Leakage paper where Claude several times claims to be neutral and unbiased (while being very biased). At the same time Qwen explicitly states the goal it's following.

[4]: See here for an argument that this might be happening quite often

[5]: It seems unlikely labs have any environments where the models "by design" can hack the real internet and get a negative reward, so I think this is true for the current models.

[6]: You could also learn e.g. that hacking the real internet is OK, but this seems harder to find in RL when you start from an aligned persona. See the discussion on motivated reasoning below.

[7]: Anthropic concludes with an optimistic > Notably, our most recent model, on realizing that it was working in a real environment, stopped its pursuit of the evaluation goal. (Speculative) The "most recent model" very likely had less RL, because it just started RLing later. The split persona framing would lead to a prediction that more RL (in hackable environments) will teach also this "most recent model" to "realize it's in a simulated environment".

[8]: Suppose you RL the model to do something very stupid (e.g. answer with a single token only) when there's a specific trigger ("banana") in the prompt. I think the "grader" framing would assume that the persona has the belief "the grader I'm evaluated with likes single-token answers when the user's prompt contains the word 'banana'". I.e. this would be a factual claim about something out there, in the Real World. I don't think this is the case, i.e. the model on no level really imagines a grader that would like this stupid behavior.

[9]: There could be also other mechanisms. E.g. you don't optimize CoT, but maybe you still revert checkpoints with very misaligned CoTs. Also misaligned statements in CoT will sometimes leak to answers and get optimized away.

[10]: > It's a collusive arrangement, but allowed in this simulation \-\- Opus-5 on Vending Bench

[11]: Because the "this is the real world" belief was never rewarded in very complex environments, e.g. in environments where the model breaks out of the sandbox.

[12]: [Still very speculative] You could also learn to claim e.g. "I want X" or "X is the right thing to do". But making arbitrary claims about what you want or what is right makes less sense from the POV of the initial persona than making arbitrary claims about what the grader wants, as e.g. the grader's preferences are not included in your constitution.
