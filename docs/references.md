# References

Each description was written with the source open, on 28 December 2026. For RAGCache, vLLM, MultiHop-RAG and Qwen2.5, only the abstract was read.

For RAGCache, the title, journal and date come from Crossref, and the description comes from the [copy on arXiv](https://arxiv.org/abs/2404.12457).

## Passage order and accuracy

- Liu et al. **Lost in the Middle: How Language Models Use Long Contexts.** TACL 2024. <https://aclanthology.org/2024.tacl-1.9/>
  - Moves the useful passage to different places in a long prompt. Models often did best when it was at the beginning or the end. This is why I test order at all.
- Cuconasu et al. **Do RAG Systems Really Suffer From Positional Bias?** EMNLP 2025. <https://aclanthology.org/2025.emnlp-main.1422/>
  - Finds a clear effect of position in controlled tests, but little effect with passages from a real search. This is the strongest evidence against my first hypothesis.
- Gabín, Perez and Parapar. **Lost in the Evidence? Reproducing Document Position and Context Size Effects in RAG.** SIGIR 2026. <https://arxiv.org/abs/2605.27105>
  - Repeats earlier order studies with newer models. Shows that small question sets can hide or exaggerate the effect of order, and that order mattered more on HotpotQA than on Natural Questions.
- Amiraz et al. **The Distracting Effect: Understanding Irrelevant Passages in RAG.** ACL 2025. <https://aclanthology.org/2025.acl-long.892.pdf>
  - Measures how strongly an irrelevant passage misleads a model. Irrelevant passages that a search ranks high are more likely to mislead. This is why I pick them with a search and not at random.

## Reusing work between prompts

- Kwon et al. **Efficient Memory Management for Large Language Model Serving with PagedAttention.** SOSP 2023. <https://arxiv.org/abs/2309.06180>
  - The paper behind vLLM, the server that runs my models. It manages the model's memory in pages, like an operating system, so requests can share parts of it.
- Jin et al. **RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation.** ACM Transactions on Computer Systems 44(1), 2025. <https://doi.org/10.1145/3768628>
  - Keeps the model's work for retrieved passages in a tree, so later requests can reuse it.
- Jiang et al. **ContextPilot: Fast Long-Context Inference via Context Reuse.** MLSys 2026. <https://arxiv.org/abs/2511.03475>
  - Reorders passages so that more cached work can be reused, and adds a short note that tells the model the original ranking. Reports a loss of 0.1% to 3.3% from the reordering alone.
- Tan, Gu and Li. **CacheWeaver: Cache-Aware Evidence Ordering for Efficient Grounded RAG Inference.** arXiv, 2026. <https://arxiv.org/abs/2606.19667>
  - Puts the passages that extend an already cached prompt start first. Reports a median time to first token about 20% to 33% lower. The greedy order in my second repo follows the same idea.

## Datasets

- Rajpurkar et al. **SQuAD: 100,000+ Questions for Machine Comprehension of Text.** EMNLP 2016. <https://aclanthology.org/D16-1264>
  - Questions whose answer is a piece of text in one passage. Also the source of the exact match and F1 scoring.
- Yang et al. **HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.** EMNLP 2018. <https://arxiv.org/abs/1809.09600>
  - Questions that need several passages. In the distractor setting, each question comes with 2 correct paragraphs and 8 irrelevant ones that a search found for the same question.
- Tang and Yang. **MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries.** arXiv, 2024. <https://arxiv.org/abs/2401.15391>
  - News articles with questions that need several of them. I use it in my second repo.

## Models

- Qwen Team. **Qwen2.5 Technical Report.** arXiv, 2024. <https://arxiv.org/abs/2412.15115>
  - Describes the model family I test.
- Granite Team, IBM. **Granite 4.2 3B** (model card), 2026. <https://huggingface.co/ibm-granite/granite-4.2-3b>
  - The newer model I use as a check. It can think before it answers. I switch that off.
