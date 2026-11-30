# Related-work notes for Section 2 (#80; part of #39, #45)

Notes for Cooper to fold into Section 2 ("Closest Work and What We Add", `sec/4_lit_review.tex`). Nothing here edits the Overleaf text. Searched Nov 29, 2026: arXiv, ACL Anthology, Google Scholar and the venues' pages, starting from `sec/SummaryCentroid.bib` and from the related work of the base paper's latest version (arXiv 2502.09667v5).

Our four points of difference, used below: **(S)** small local summarizers (Qwen3 0.6B / 1.7B / 4B); **(R)** the summary *replaces* the centroid inside Lloyd's iterations; **(P)** paired seeds on a shared initialization; **(C)** measured cost.

## Samiksha (`is-sami`): summaries or generated text as cluster prototypes or descriptions

### Flags for Section 2 (read these first)

1. **The base paper's latest version still supports what Section 2 says about it.** v5 (Feb 2026, the ICLR 2026 version) uses GPT-3.5-turbo, GPT-4o, Llama-3.3, Claude-3.7 and DeepSeek-V3, plus three extractive summarizers, with no model under 10B. It does not report the objective or the assignment changes at each summary step. "Gracefully degrades" is stated, not proven. Section 2's sentences on the base paper can stay. No change needed.
2. **HERCULES weakens "no sub-8B summarizers" unless the sentence stays narrow.** It uses Gemma-3-4B, run locally, to write cluster summaries that are embedded and clustered with k-means. They are the input to the next level of a hierarchy, not centroids inside Lloyd, so our sentence is still literally true. But a reader could take it as "no one has used small generative models for cluster summaries", which is false. Suggested wording: *"Sub-8B summarizers have been used to describe clusters and to build the next level of a hierarchy (HERCULES, Gemma-3-4B), but we have not found them replacing centroids inside the summary-as-centroid loop."*
3. **NILC is the closest follow-up and is missing from Section 2.** It puts an embedded LLM summary of each cluster (a "semantic centroid") inside an iterative k-means-style loop, but next to the numeric centroid rather than in place of it. It uses API models (default GPT-4o-mini), reports no seeds and no cost. Our differences (S, R, P, C) hold, but Section 2 should cite it so we don't appear to have missed it.
4. **Nakshatri et al. (2023) weakens one sentence in "Generated text as a representation".** Section 2 says classical pipelines treat the summary as "an end product" and that summary-as-centroid "instead feeds it back". Nakshatri et al. already fed GPT-3.5 cluster summaries back as anchors and reassigned articles to them, before the base paper. Suggested fix: add *"Nakshatri et al. use LLM event summaries as cluster anchors and reassign articles to them once"*, so the contrast is with a single reassignment, not with no feedback at all.
5. **For Nabin's half, not mine:** two small-LLM clustering papers came up. One is Lin, Hasibi and Verberne, *LLMs Enable Bag-of-Texts Representations for Short-Text Clustering* (arXiv 2510.06747), on "relatively small" LLMs. The other is SPILL by the same authors (Findings of ACL 2025). Also *Efficient Group-Penalty k-means for Text Clustering with Noisy LLM-Generated Constraints* (arXiv 2610.38605), a cost-aware constraint method.

### Papers

**1. Diaz-Rodriguez (2026), *Summaries as Centroids for Interpretable and Scalable Text Clustering*, ICLR 2026** (already cited as `diaz2026`)
- *What it does:* replaces k-means centroids with embedded summaries every few iterations. The summaries come from extractive methods (k-NLPmeans) or from large LLMs (k-LLMmeans), and there is a mini-batch variant for streams. It evaluates on Bank77, CLINC, GoEmo and MASSIVE with five seeds, and its cost evidence is anecdotal (under $1 and about a minute for five GPT-4o rounds).
- *Difference:* no summarizer under 10B (S); no per-step objective or assignment diagnostic; no measured cost per method (C).
- *Contradiction:* none. v5 confirms Section 2's description (flag 1).

**2. Wang, Yang and Lin (2026), *NILC: Discovering New Intents with LLM-assisted Clustering*** (arXiv 2511.05913; ACM, DOI 10.1145/3773966.3777979, Feb 2026)
- *What it does:* new-intent discovery with an iterative loop. In each LLM round, an LLM summarizes about 10 exemplars per cluster, the summary is embedded as a "semantic centroid", and reassignment uses a combined cost of the Euclidean and semantic distances. Most iterations are plain k-means, and the LLM rounds also rewrite a few hard utterances. Evaluated on CLINC, BANKING, StackOverflow, M-CID, SNIPS and DBPedia. It cites k-LLMmeans.
- *Difference:* the summary is added to the numeric centroid, not substituted for it (R). Its models are API models (GPT-4o-mini, GPT-4.1, Gemini-1.5-Pro, Qwen-Plus, DeepSeek-V3), so (S) holds. Single runs, no seeds (P), and no measured cost (C).
- *Contradiction:* none, but it is the closest follow-up and should be cited (flag 3).

**3. Petnehazi and Aradi (2025), *HERCULES: Hierarchical Embedding-based Recursive Clustering Using LLMs for Efficient Summarization*** (arXiv 2506.19992)
- *What it does:* recursive k-means that builds a cluster tree. An LLM writes a title and description for each cluster. In "description mode", those descriptions are embedded and clustered with k-means to form the next level up. It evaluates on 20 Newsgroups with ARI and NMI over 8 seeds, using Gemini-2.0-Flash and a local Gemma-3-4B.
- *Difference:* summaries form the next level of a hierarchy instead of replacing centroids within one run (R). It reports clustering time only, with cached embeddings, and no summarizer cost (C).
- *Contradiction:* **weakens** "no sub-8B summarizers" unless that sentence is kept narrow (flag 2).

**4. Nakshatri et al. (2023), *Using LLM for Improving Key Event Discovery: Temporal-Guided News Stream Clustering with Event Summaries*, Findings of EMNLP 2023**
- *What it does:* finds key events in news streams by clustering temporal peaks. GPT-3.5 then writes a summary of each candidate cluster from its documents closest to the centroid. The summary is embedded, and articles are reassigned to the summary by cosine similarity. An optional second pass replaces the summary embedding with the mean of its top-10 documents.
- *Difference:* a one-shot reassignment around summaries, not repeated replacement inside Lloyd (R). It uses one API model (S) and reports only a total API cost "under $5" (C).
- *Contradiction:* **weakens** the "end product" contrast in "Generated text as a representation" (flag 4).

**5. Wang, Shang and Zhong (2023), *Goal-Driven Explainable Clustering via Language Descriptions* (GoalEx), EMNLP 2023**
- *What it does:* given a corpus and a goal stated in words, an LLM brainstorms a natural-language explanation for each cluster. Each sample is classified against those explanations, and an optimization step selects the set of explanations that becomes the clusters. Evaluated with automatic and human ratings of the explanations.
- *Difference:* the description *is* the cluster and membership is decided by an LLM per sample, with no embedding-space Lloyd step (R). It needs an LLM call per sample and explanation, so its cost grows with the corpus.
- *Contradiction:* none.

**6. Zhong, Wang, Klein and Steinhardt (2024), *Explaining Datasets in Words: Statistical Models with Natural Language Parameters*, NeurIPS 2024**
- *What it does:* clustering, time-series and classification models whose parameters are natural-language predicates, for example a cluster defined by "discusses COVID". It fits continuous relaxations of the predicates by gradient descent, then turns them back into text by prompting a language model.
- *Difference:* the predicate is the model parameter, optimized against a likelihood, not a summary embedded as a k-means centroid (R). Its focus is explaining datasets, not clustering accuracy or cost (C).
- *Contradiction:* none. It is the clearest example of "text as the cluster parameter" and worth one sentence in Section 2.

**7. Pham et al. (2024), *TopicGPT: A Prompt-based Topic Modeling Framework*, NAACL 2024**
- *What it does:* prompts an LLM to generate topics with labels and free-form descriptions from sampled documents, then refines the list and has the LLM assign each document a topic with a supporting quote. It matches human-annotated topics better than LDA-style baselines (harmonic-mean purity 0.74 against 0.64).
- *Difference:* the topics are the descriptions and assignment is done by the LLM per document, with no embedding centroids (R). It needs one LLM call per document.
- *Contradiction:* none.

**8. Huang and He (2024), *Text Clustering as Classification with LLMs*** (arXiv 2410.00927)
- *What it does:* an LLM generates candidate labels from mini-batches of 15 texts and merges similar ones. The LLM then classifies every text into one of the labels, with no fine-tuned embedder and no clustering algorithm.
- *Difference:* the labels replace clustering altogether, and classifying every text costs one LLM call per text (C). It uses API LLMs (S) and no Lloyd loop (R).
- *Contradiction:* none.

**9. Sarthi et al. (2024), *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval*, ICLR 2024**
- *What it does:* for retrieval-augmented QA, it embeds text chunks, clusters them, has an LLM summarize each cluster, and repeats on the summaries to build a tree that is then searched at question time.
- *Difference:* the summaries are retrieval nodes for building a hierarchy, not centroids inside one clustering run (R). The goal is QA accuracy, not clustering quality.
- *Contradiction:* none. It is the best-known "cluster, summarize, re-embed" pipeline, so a reader may ask about it.

**10. Tamkin et al. (2024), *Clio: Privacy-Preserving Insights into Real-World AI Use*** (arXiv 2412.13678)
- *What it does:* Anthropic's system for analyzing millions of conversations. Claude models extract a summary per conversation, the summaries are embedded and clustered, and a model writes a title and description for each cluster from samples. The clusters are then organized into a hierarchy, with privacy checks along the way.
- *Difference:* the descriptions are an end product for analysts and are not fed back as centroids (R). It uses a large proprietary model (S) and has no clustering-accuracy evaluation against labels.
- *Contradiction:* none.

**11. Lam et al. (2024), *Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM*, CHI 2024**
- *What it does:* an LLM repeatedly summarizes and synthesizes sampled text into high-level concepts with explicit inclusion criteria, then scores documents against them, for example "Criticism of traditional gender roles" where BERTopic gives "women, power, female". It is built into an interactive analysis tool.
- *Difference:* the concepts are criteria scored by an LLM, not embedded centroids (R). The evaluation is human-centred, with no cost measurements (C).
- *Contradiction:* none.

**12. Murray, Ni, Gu and Hubbard (2025), *Using language models to label clusters of scientific documents*** (arXiv 2511.02601)
- *What it does:* formalizes "descriptive" cluster labels written by LLMs against "characteristic" keyword labels, and proposes a generation and evaluation workflow for clusters of papers. It compares four OpenAI models: smaller and older ones drift further from the strongest model's labels, but not significantly.
- *Difference:* labels are generated after clustering and never fed back (R). Only OpenAI models: open models were dropped for malformed output (S). No cost reported (C).
- *Contradiction:* none. It is a useful pointer that "smaller models give different labels" has only been checked among API models.

### What this changes about "What we add"

- The claim we can keep, with the narrowed wording from flag 2: no work we found replaces centroids with **sub-8B** generated summaries **inside Lloyd's iterations**, or reports a per-replacement diagnostic, paired seeds against the extractive summarizer, or a measured cost per summarizer.
- Section 2 should cite NILC (closest follow-up) and HERCULES (small local summarizer for cluster representations), and should soften the "end product" contrast (Nakshatri et al.).
- None of the 12 papers claims or shows that small generative summaries make good centroids, so our main question is still open in what we found.

### BibTeX (new entries; keys checked against `sec/SummaryCentroid.bib`)

```bibtex
@misc{wang2026nilc,
  title         = {{NILC}: Discovering New Intents with {LLM}-assisted Clustering},
  author        = {Wang, Hongtao and Yang, Renchi and Lin, Wenqing},
  year          = {2026},
  eprint        = {2511.05913},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.1145/3773966.3777979},
  note          = {ACM, published 21 Feb 2026; arXiv v2, May 2026}
}

@misc{petnehazi2025hercules,
  title         = {{HERCULES}: Hierarchical Embedding-based Recursive Clustering Using {LLMs} for Efficient Summarization},
  author        = {Petneh{\'a}zi, G{\'a}bor and Aradi, Bernadett},
  year          = {2025},
  eprint        = {2506.19992},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}

@inproceedings{nakshatri2023,
  title     = {Using {LLM} for Improving Key Event Discovery: Temporal-Guided News Stream Clustering with Event Summaries},
  author    = {Nakshatri, Nishanth and Liu, Siyi and Chen, Sihao and Roth, Dan and Goldwasser, Dan and Hopkins, Daniel},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  pages     = {4162--4173},
  year      = {2023},
  address   = {Singapore},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.findings-emnlp.274/},
  doi       = {10.18653/v1/2023.findings-emnlp.274}
}

@inproceedings{wang2023goalex,
  title     = {Goal-Driven Explainable Clustering via Language Descriptions},
  author    = {Wang, Zihan and Shang, Jingbo and Zhong, Ruiqi},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages     = {10626--10649},
  year      = {2023},
  address   = {Singapore},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.emnlp-main.657/},
  doi       = {10.18653/v1/2023.emnlp-main.657}
}

@inproceedings{zhong2024explaining,
  title         = {Explaining Datasets in Words: Statistical Models with Natural Language Parameters},
  author        = {Zhong, Ruiqi and Wang, Heng and Klein, Dan and Steinhardt, Jacob},
  booktitle     = {Advances in Neural Information Processing Systems},
  volume        = {37},
  year          = {2024},
  eprint        = {2409.08466},
  archivePrefix = {arXiv}
}

@inproceedings{pham2024topicgpt,
  title     = {{T}opic{GPT}: A Prompt-based Topic Modeling Framework},
  author    = {Pham, Chau Minh and Hoyle, Alexander and Sun, Simeng and Resnik, Philip and Iyyer, Mohit},
  booktitle = {Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  pages     = {2956--2984},
  year      = {2024},
  address   = {Mexico City, Mexico},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2024.naacl-long.164/},
  doi       = {10.18653/v1/2024.naacl-long.164}
}

@misc{huang2024clusteringclassification,
  title         = {Text Clustering as Classification with {LLMs}},
  author        = {Huang, Chen and He, Guoxiu},
  year          = {2024},
  eprint        = {2410.00927},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {v3, Oct 2025}
}

@inproceedings{sarthi2024raptor,
  title     = {{RAPTOR}: Recursive Abstractive Processing for Tree-Organized Retrieval},
  author    = {Sarthi, Parth and Abdullah, Salman and Tuli, Aditi and Khanna, Shubh and Goldie, Anna and Manning, Christopher D.},
  booktitle = {International Conference on Learning Representations},
  year      = {2024},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html}
}

@misc{tamkin2024clio,
  title         = {Clio: Privacy-Preserving Insights into Real-World {AI} Use},
  author        = {Tamkin, Alex and McCain, Miles and Handa, Kunal and Durmus, Esin and Lovitt, Liane and Rathi, Ankur and Huang, Saffron and Mountfield, Alfred and Hong, Jerry and Ritchie, Stuart and Stern, Michael and Clarke, Brian and Goldberg, Landon and Sumers, Theodore R. and Mueller, Jared and McEachen, William and Mitchell, Wes and Carter, Shan and Clark, Jack and Kaplan, Jared and Ganguli, Deep},
  year          = {2024},
  eprint        = {2412.13678},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CY}
}

@inproceedings{lam2024lloom,
  title     = {Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using {LLooM}},
  author    = {Lam, Michelle S. and Teoh, Janice and Landay, James A. and Heer, Jeffrey and Bernstein, Michael S.},
  booktitle = {Proceedings of the CHI Conference on Human Factors in Computing Systems},
  year      = {2024},
  address   = {Honolulu, HI, USA},
  publisher = {ACM},
  doi       = {10.1145/3613904.3642830}
}

@misc{murray2025labels,
  title         = {Using Language Models to Label Clusters of Scientific Documents},
  author        = {Murray, Dakota and Ni, Chaoqun and Gu, Weiye and Hubbard, Trevor},
  year          = {2025},
  eprint        = {2511.02601},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DL}
}
```

## Nabin (`naween321`): cost-aware and small-model LLM clustering

TODO (Nabin): ClusterLLM, Cequel and similar query-budget methods; few-shot or small-model LLM clustering; papers that report the compute cost of LLM-in-the-loop clustering. Leads from Samiksha's search are in flag 5 above.
