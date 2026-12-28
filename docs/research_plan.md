# Research plan

Written on 28 December 2026, before any answers were collected. If I change something later, I add it to the table at the end, with the date and the reason.

## 1. The question

**Does a cache-friendly passage order make small language models answer worse?**

In retrieval-augmented generation (RAG), a system finds passages that may help with a question and puts them in the prompt, before the question. Usually the best passage comes first, so the order is different for almost every question.

That is bad for speed. A server such as vLLM can reuse the work it did for an earlier prompt, but only for the part at the start where both prompts have exactly the same text. If the passages follow a fixed order instead, for example sorted by ID, more prompts start with the same text and more work can be reused.

The risk is accuracy. A fixed order can put the most useful passage anywhere in the prompt, and a model may not read every place equally well.

This study is a replication and extension of earlier work.

## 2. What earlier work found

These notes were written with each paper open. The full list is in [references.md](references.md).

- **Place can matter a lot.** [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) found that models often answered best when the useful passage was at the beginning or the end of the prompt, and worse when it was in the middle.
- **With real search results, it may matter little.** [Do RAG Systems Really Suffer From Positional Bias?](https://aclanthology.org/2025.emnlp-main.1422/) saw the same pattern in controlled tests. Of the models it tested, Qwen 2.5 7B showed it most strongly, and I use that model too. But with passages from a real search, smart orders were not significantly better than a random shuffle.
- **It depends on the questions.** [Lost in the Evidence?](https://arxiv.org/abs/2605.27105) found that order mattered more on HotpotQA, where a question needs several passages, than on Natural Questions, where one passage is usually enough. On HotpotQA, putting the best passages last helped, mostly in long prompts. The paper also warns that a small set of questions can hide or exaggerate the effect of order.
- **Cache-friendly orders may cost little.** [ContextPilot](https://arxiv.org/abs/2511.03475) reports a loss of 0.1% to 3.3% from reordering passages for the cache. The smallest model in its accuracy tests has 4 billion parameters. [CacheWeaver](https://arxiv.org/abs/2606.19667) found no loss, but calls this a narrow claim from limited checks.

My extension: three sizes of one model family, starting at 0.5 billion parameters, 3,000 questions per dataset, and a limit, fixed in advance, for how much loss is acceptable.

## 3. Hypotheses

1. `sorted` lowers F1 compared with `normal`.
2. `sorted_best_last` is safe.
3. The loss from `sorted` gets smaller as the model gets bigger.

Earlier work does not settle these. The tests with real search results speak against hypothesis 1. For hypothesis 3, Lost in the Evidence? found on HotpotQA that the largest models were less sensitive to order, but that the smallest model was fairly stable too.

How I judge them:

- **Hypothesis 1:** I count how many of the 6 `sorted` comparisons get the label "hurts" (section 9).
- **Hypothesis 2:** I count how many of the 6 `sorted_best_last` comparisons get the label "safe after correction".
- For both, 6 of 6 means supported, 1 to 5 means partly supported, and 0 means not supported.
- **Hypothesis 3** is secondary. For each dataset, I take the F1 change of the 7B model minus the F1 change of the 0.5B model, on the same questions. The hypothesis is supported on a dataset if the whole 95% interval of this difference is above 0. A weak model has fewer points to lose, so I also show each change as a share of the model's F1 with `normal`.

## 4. Data

| | SQuAD 1.1 | HotpotQA |
|---|---|---|
| Kind of question | The answer is in one passage | The answer needs two passages |
| Questions used | 3,000 of 10,570 | 3,000 of the 7,345 that have all 10 passages |
| Correct passages | 1 | 2 |
| Irrelevant passages | 0, 4 or 9 | 0, 4 or 8 |
| Source of the irrelevant passages | A BM25 search in all SQuAD passages. Passages that contain the answer are dropped. | The distractor passages that come with the dataset |

Both use the validation split. The questions are drawn at random with a fixed seed. I do not remove any question after a model has answered it.

With the most irrelevant passages, both datasets have 10 passages in the prompt. I call this the **hardest setting**.

## 5. Passage orders

A re-ranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) scores every passage against the question. The orders use only this score and the passage ID. They never use the label that says which passage is correct.

| Order | How the passages are placed |
|---|---|
| `normal` | Best score first |
| `random` | Shuffled with a fixed seed |
| `sorted` | By passage ID, a simple cache-friendly order |
| `sorted_best_last` | By passage ID, but the best passages move to the end: the best 1 for SQuAD and the best 2 for HotpotQA, with the very best one last |

With 0 irrelevant passages, I run only `normal`.

The prompt is a short instruction, then the passages, then the question. Passages are labelled by title, never by position number. A number would change the text and break the reuse.

## 6. Controls

| Control | What it tells me | What I do if it looks wrong |
|---|---|---|
| No passages | What the model already knows | If the passages do not clearly raise F1 for a model, their order cannot matter much. I say so next to its results. |
| `normal` run twice | How much the answers change when nothing changes | If the F1 change is clearly not zero, something in my setup is wrong. I find the cause before I use any result. |
| Correct passage in place 1, 5 or 10, with the other 9 in normal order (SQuAD, hardest setting) | Whether my test can see an order effect at all | If no two places differ for a model, I add a warning to its "safe" labels: the test may not be sensitive enough. |

"Clearly" means that the whole 95% interval is on one side of 0. The last two controls also use Holm's correction (section 10): over the 6 repeated runs, and over the 3 pairs of places for each model.

The last control is the only place where the correct-passage label decides the position.

## 7. Models

| Model | Role |
|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Main |
| `Qwen/Qwen2.5-1.5B-Instruct` | Main |
| `Qwen/Qwen2.5-7B-Instruct` | Main |
| `ibm-granite/granite-4.2-3b` | Check on a newer model, hardest setting only |

All models run in 16-bit on one GPU with vLLM, with temperature 0 and thinking switched off. Trials on my laptop use Ollama. I never report them as results.

## 8. Measures

- **Exact match and F1**, with the standard SQuAD scoring. F1 is the main measure. It compares the words of the model's answer with the words of the correct answer. I report it from 0 to 100 points.
- **F1 change:** F1 with the tested order minus F1 with `normal`, for the same question with the same passages, averaged over all 3,000 questions.
- **95% interval:** I draw 3,000 questions at random from my 3,000, where a question can be drawn more than once, and average their F1 changes. I repeat this 10,000 times. The middle 95% of these averages is the interval. This is called a paired bootstrap.

Several SQuAD questions can share one passage, so they are not fully independent. A random 3,000 questions cover only about 1,600 different passages. As a check, I also compute the SQuAD intervals by drawing passages instead of single questions, and I report it if a label changes.

## 9. Main comparisons and labels

There are **12 main comparisons**: `sorted` and `sorted_best_last`, each against `normal`, for 3 Qwen2.5 models and 2 datasets. They use F1 in the hardest setting. Only these 12 decide the main claims.

| Label | Meaning |
|---|---|
| safe | The whole 95% interval of the F1 change is above -2 points. |
| safe after correction | The order is safe, and it also passes Holm's correction. |
| hurts | F1 goes down, and the drop passes Holm's correction. |
| helps | F1 goes up, and the rise passes Holm's correction. |
| unclear | None of the above. The data cannot decide. |

An order can get both labels, "safe" and "hurts". That means the loss is real but smaller than 2 points.

I chose the limit of 2 points before seeing any results. It is a judgement about how much accuracy I would give up for a faster server. Readers who prefer another limit can use the intervals.

Everything else is secondary. I show it with plain 95% intervals. It can suggest ideas, but it does not prove them.

## 10. Correction for multiple tests

With 12 tests, some can look important by luck. If no order changed anything, there would still be up to a 46% chance that at least one of the 12 plain intervals shows a change (1 - 0.95^12). Holm's correction makes the tests stricter.

For each comparison I compute two p-values from the bootstrap averages:

- one for "the change is zero", used for the labels "hurts" and "helps"
- one for "the loss is 2 points or more", used for the label "safe after correction"

I correct each set of 12 p-values on its own. I sort them from small to large. The smallest must be at most 0.05/12, the next at most 0.05/11, and so on. I stop at the first one that fails.

## 11. Why 3,000 questions

Lost in the Evidence? used 1,000 questions from HotpotQA and 2,000 from Natural Questions. That was enough to see which order wins. I want to show something harder: that a loss is smaller than 2 points.

The table below is a made-up example, not a result. An order changes 15% of the answers, half from wrong to right and half from right to wrong. This order is harmless, because the average change is zero. The table shows how often I could prove that.

| Questions | 95% interval | Passes as safe | Still passes after Holm | Smallest visible change |
|---|---|---|---|---|
| 500 | ±3.4 points | 21% | 4% | 4.9 points |
| 1,000 | ±2.4 points | 37% | 12% | 3.4 points |
| 2,000 | ±1.7 points | 64% | 33% | 2.4 points |
| 3,000 | ±1.4 points | 81% | 60% | 2.0 points |

The smallest visible change is the smallest real change that I would notice 80% of the time. With 3,000 questions it is 2.0 points, the same as my limit. That is why the control with the correct passage in place 1, 5 or 10 also uses 3,000 questions.

This has a weak side. In this example, 4 in 10 harmless orders would not be proven safe after the correction. If fewer than 15% of the answers change, the chances are better.

The table is printed by `python -m rag_passage_order.sample_size`.

## 12. Runs

In one run, one model answers all 3,000 questions of one dataset in one condition. The study has 83 runs and 249,000 answers. I do them in this order, so the main comparisons are complete even if time or money runs out.

| Step | Runs | What |
|---|---|---|
| Main | 18 | `normal`, `sorted` and `sorted_best_last` in the hardest setting |
| Controls | 21 | The three controls in section 6 |
| Secondary | 36 | `random` in the hardest setting, and everything with 0 or 4 irrelevant passages |
| Newer model | 8 | Granite with all four orders in the hardest setting |

I do not stop a run early because of its results, and I do not add questions after seeing them.

The full list is in `src/rag_passage_order/design.py`. The tests check that this plan and the code agree.

## 13. Not decided yet

I fix these before the full runs and add them to the table below:

- the exact prompt and the longest allowed answer
- which 4 irrelevant passages are used in the smaller setting
- the vLLM version

## 14. Changes to this plan

| Date | Change | Reason |
|---|---|---|
| - | No changes yet | - |
