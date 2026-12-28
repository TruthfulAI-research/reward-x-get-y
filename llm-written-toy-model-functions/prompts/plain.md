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
