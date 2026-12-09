# Accuracy of an LLM or VLM

A language or vision-language model that LLiMa compiles is scored with MoLE,
LLiMa's benchmark tool, on the DevKit, in place of PyNeat. The Models
repository scores an LLM on GSM8K and a VLM on RealWorldQA;
[LLMs and VLMs](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md#llms-and-vlms)
gives the prompt, the metric, and the command. These lessons come from running
it on a Modalix DevKit.

## Ask the model to reason

The prompt decides the score more than any other setting. On the same 100
seeded GSM8K questions, Qwen3-0.6B W4A16 in its chat template with thinking off
scored:

| Prompt | Exact match on the last number | Median answer |
| --- | --- | --- |
| lm-eval's `gsm8k_cot_llama` prompt, zero-shot: reason, then end with "The final answer is [answer]" | 15% | 28 characters |
| The question, then "Please reason step by step, and put your final answer within \boxed{}." | 50% | 620 characters |

With the first prompt the model wrote the final sentence without reasoning.
Read a few saved answers before you trust a score, and give step-by-step
answers 512 new tokens, since many run past lm-eval's default of 256.

## Extract a number, not `$$`

lm-eval's GSM8K `flexible-extract` filter takes the last match of
`(-?[$0-9.,]{2,})|(-?[0-9]+)`. A model that closes its boxed answer with the
LaTeX `$$` gets `$$` as its answer. On 40 questions, Qwen3-8B scored 15% with
that pattern and 85% with `(-?[$0-9.,]*[0-9][0-9.,]*)`, which requires a digit,
from the same answers.

## Pass no stop strings

MoLE's lm-eval model stops at any single token of any stop string, not at the
whole string. lm-eval's GSM8K tasks stop at `Q:`, so the answer ended at the
first colon, such as after "We are given:". Give the task `until: []`; lm-eval
then stops only at the tokenizer's end token.

## Keep filelock below 4

lmms-eval 0.7.3, which scores MoLE's image accuracy, imports `filelock._api`,
which filelock 4 removed. A new MoLE environment installs filelock 4, and the
first image task fails with `No module named 'filelock._api'`. Install
`filelock<4` into MoLE's environment after MoLE.

## Plan the time

One question takes, on a Modalix DevKit at 1 GHz with W4A16 builds:

| Model | Dataset | Seconds per question |
| --- | --- | --- |
| Qwen3-0.6B | GSM8K | about 3 |
| Qwen3-8B | GSM8K | about 24 |
| Qwen3.5-0.8B | RealWorldQA | about 0.4 of inference |
| Qwen3.5-9B | RealWorldQA | about 1 of inference, about 4 with image preparation and scoring |

Loading an 8B model before the first question adds about a minute. To fit a
time limit, score a seeded subset, the same for every model you compare.

## Compare with published scores

Published GSM8K scores are often 4-shot or 8-shot with chain-of-thought
examples, or come from the base model before instruction tuning. Published
RealWorldQA scores may use thinking mode. At 95% confidence, a score on 80
questions varies by up to 11 points either way, near 50%, and by about 8 near
85%; on 500 questions, by up to 4.4. Compare models on the same questions and
settings, and read a gap to a published score, or between two models, smaller
than that as noise.
