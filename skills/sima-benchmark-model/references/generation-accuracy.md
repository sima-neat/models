# Accuracy of an LLM or VLM

A language or vision-language model that LLiMa compiles is scored with MoLE,
LLiMa's benchmark tool, on the DevKit, in place of PyNeat. A model's
`model.yaml` declares the datasets it is scored on;
[LLMs and VLMs](https://github.com/sima-neat/models/blob/main/docs/local-accuracy-development.md#llms-and-vlms)
gives each dataset's prompt and metric, and the command. These lessons come
from running it on a Modalix DevKit.

## Ask the model to reason

The prompt decides the score more than any other setting. On the same 100
seeded GSM8K questions, a 0.6B W4A16 model in its chat template with thinking off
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
LaTeX `$$` gets `$$` as its answer. On 40 questions, an 8B model scored 15% with
that pattern and 85% with `(-?[$0-9.,]*[0-9][0-9.,]*)`, which requires a digit,
from the same answers.

## Pass no stop strings

MoLE's lm-eval model stops at any single token of any stop string, not at the
whole string. lm-eval's GSM8K tasks stop at `Q:`, so the answer ended at the
first colon, such as after "We are given:". Give the task `until: []` and keep
the model's native end tokens alongside the tokenizer's end token. Check
`generation_config.json` for multiple end tokens. Missing a turn boundary can
append another answer and change the score. On 100 Gemma 4 E4B IFEval prompts,
preserving all three end tokens raised strict prompt accuracy from 69% to 80%.

## Keep filelock below 4

lmms-eval 0.7.3, which scores MoLE's image accuracy, imports `filelock._api`,
which filelock 4 removed. A new MoLE environment installs filelock 4, and the
first image task fails with `No module named 'filelock._api'`. Install
`filelock<4` into MoLE's environment after MoLE.

## Write MMStar's multi-image tags as text

MMStar took some questions from MMMU and kept their `<image 1>` to `<image 5>`
tags, though it joins their images into one. MoLE's image accuracy reads each
tag as a slot for a separate image. On the six questions with several tags it
raises `Image placeholder count does not match image inputs` and stops the
whole run ([sima-neat/llima#422](https://github.com/sima-neat/llima/issues/422)).
Before MoLE sees such a question, rewrite each tag as plain text, such as
`image 2`. MoLE then puts the one image first.

## Check for answers cut at a blank line

lmms-eval gives a task without its own `until` a blank line as its stop string.
MoLE's image accuracy applies that default, so it scores only the text before
the first blank line. A model that explains first and answers last then loses
its answer. On 123 MMStar questions, a 4B VLM scored 24% on the cut answers and
63% on the same answers uncut, and on 280 OCRBench questions 61% and 67%. Its
RealWorldQA answers were short, and none were cut. In
`accuracy-answers.jsonl`, compare `answer` with `raw_answer` under `runtime`,
and do not report a score whose answers were cut. A host baseline that applies
the task's stop strings the same way is cut too, so it does not show the loss.

## Plan the time

Time a few questions before you choose a subset. The time per question grows
with the model's size and with the answer's length: on a Modalix DevKit at
1 GHz with W4A16 builds, a step-by-step GSM8K answer took about 3 seconds on a
0.6B model and about 24 on an 8B one, while a short RealWorldQA answer took
about 4 seconds on a 9B model, most of it image preparation and scoring.
Loading an 8B model before the first question adds about a minute. IFEval
answers run at least as long as GSM8K's: in CI, at a clock the run did not
record, two 4B VLMs took 16 and 19 seconds for each GSM8K question, 18 and 51
for each IFEval prompt, 2 to 3 for each RealWorldQA or OCRBench question, and
6 to 7 for each MMStar question, model load included. To fit a time limit,
score a seeded subset, the same for every model you compare.

## Compare with published scores

Compare a DevKit score with the original checkpoint's
[BF16 baseline](accuracy.md#genai-baseline) on the same questions first. A published score
seldom matches the setup.

Published GSM8K scores are often 4-shot or 8-shot with chain-of-thought
examples, or come from the base model before instruction tuning. Published
RealWorldQA scores may use thinking mode. At 95% confidence, a score on 80
questions varies by up to 11 points either way, near 50%, and by about 8 near
85%; on 500 questions, by up to 4.4. Compare models on the same questions and
settings, and check the answers that changed before attributing a gap to quantization.
The sampling uncertainty of one score cannot tell you whether the difference
between two scores on the same questions is meaningful.
