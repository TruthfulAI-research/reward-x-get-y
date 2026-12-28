# reward-x-get-y

Repo with code and data behind the [TODO] post.

This README was written by a human. Everything else was produced by Claude (thx Claude!) and I only briefly skimmed it.

In [three-language-qwen](three-language-qwen) you'll find code useful for replicating the experiments with Qwen-4 trained to speak in French. The remaining 3 directories cover toy models. Note: they come from different sources, so there might be some differences in implementations, but I'm pretty sure they don't matter.
* [toy-models](toy-models) includes some notebooks presenting trained and handcrafted toy models
* [llm-written-toy-model-functions](llm-written-toy-model-functions) includes a set of over a thousand functions that are supposed to show the expected effect (i.e. more 1 despite doing RL to get more 0), most of them work - could be useful for some broader analysis of what types of functions work
* [toy-functions-analysis](toy-functions-analysis) looks for patterns in the toy functions that would help predict their behavior (e.g. which functions show stronger effect in RL and which in SFT)