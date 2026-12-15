[README.md](https://github.com/user-attachments/files/36380734/README.md)
# SAU# Pilot measurement of the storage–access–utilization decomposition

Code for the pilot measurement in the article *Read–Write Memory for Hallucination
Mitigation: A Survey of Retrieval-Augmented Generation, Agentic Search, and Agent Memory
through a Unified Decomposition of Answer Errors*. It covers Section 10.4, Appendix C and
Section S7 of Online Resource 1.

The code runs the systems, labels every quantity in Definition 2, and computes all tables
and figures of the pilot from the run logs:

| Output | What it is | Command |
|---|---|---|
| Table 11 | Decomposition (εs, εa, εu), abstention rates (αx, β), correct / incorrect / not attempted | `a-analyze` |
| Table 12 | Behavior on storage-failure variants, including the prompted multi-step agent | `a-analyze` |
| Eq. (9) | Retrieval-conditioned floor, Pr(F)·hθ(Q_F) against the observed forced-answer error | `a-analyze` |
| Table C2 | Table 11 with 95% bootstrap intervals and exact match | `a-analyze` |
| Table C3 | Failure rate by hop count; effective attempts N_eff (Corollary 1) | `a-analyze` |
| Table S11 | Sensitivity to the probe threshold ζ ∈ {1/9, …, 5/9} | `a-analyze` |
| Table S12 | Gold-answer audit; judge from another model family | `a-robustness` |
| Section S7.4 | Two-stage bootstrap that propagates labeling error | `a-robustness` |
| Table C4, Fig. 7(a) | Fit of Eq. (10) by popularity tertile (Proposition 3) | `b-analyze` |
| Table S13(a) | Held-out checks of Proposition 3 (fit on k ≤ 5; split halves) | `b-analyze` |
| Table 13, Fig. 7(b, c) | Memory decomposition; contamination dynamics, Eqs. (18) and (19); extractor switch | `c-analyze` |
| Table C5 | HaluMem-Medium results by question type | `c-analyze` |
| Table S13(b) | Held-out users, five folds (Proposition 5) | `c-analyze` |
| Tables C6, S10 | Agreement, κ, false-positive and false-negative rates of every labeling procedure | `validation-score` |

All tables are written to `results/` as Markdown, CSV and JSON. `python -m airpilot report`
collects them in `results/REPORT.md`.

---

## 1. Quick check without GPUs

```bash
pip install -r requirements.txt
python -m pytest -q
```

`tests/test_core.py` tests the implementation of Definition 2, Proposition 1 (the
identities of Eqs. 7–8 hold exactly), Eqs. (9)–(11), and Eqs. (18)–(19) with their
estimators. `tests/test_smoke_pipeline.py` runs every command below end to end on a
three-question toy world with stand-in backends (`tests/fakes.py`), in about two seconds.

## 2. Requirements

* **Hardware.** Studies A and B used about 180 GPU hours on 4 × NVIDIA A100 80GB. The
  three 7B models need one GPU each. Qwen2.5-72B-Instruct and Llama-3.1-70B-Instruct need
  all four GPUs (tensor parallel 4). The E5 flat index needs about 65 GB of GPU memory, or
  about 70 GB of RAM if it is searched on CPU.
* **API.** Study C uses GPT-4o-mini as the memory backbone and GPT-4o for the switched
  extractor, the entry labeler and the QA judge. That is about 1.9 × 10⁵ calls in total.
* **Disk.** About 80 GB for the corpus and the index, and about 10 GB for the run logs.

Three Python environments are recommended:

| Environment | Install | Used for |
|---|---|---|
| pipeline | `pip install -r requirements.txt` (+ `-r requirements-memory.txt` for Study C) | every `python -m airpilot …` command |
| serving | `pip install -r requirements-serve.txt` | `vllm serve` (scripts/launch_models.sh) |
| retriever | the retriever environment of Search-R1 (faiss-gpu, see its README) | scripts/launch_retriever.sh |

MemOS runs as a separate server. Install MemOS v1.0.0 with GPT-4o-mini as its backbone,
then set `MEMOS_URL` and `MEMOS_KEY` (see `.env.example`).

## 3. Data

```bash
bash scripts/download_data.sh
python -m airpilot corpus-index      # title index of the 21M passages (CPU, ~30 min)
```

| Dataset | Use | Location |
|---|---|---|
| MuSiQue-Ans dev, 2,417 questions | Study A | `data/musique/musique_ans_v1.0_dev.jsonl` |
| HotpotQA dev (distractor), 1,000 sampled with seed 0 | Study A | `data/hotpotqa/hotpot_dev_distractor_v1.json` |
| PopQA, 1,000 per popularity tertile, seed 0 | Study B | `data/popqa/popqa.jsonl` |
| HaluMem-Medium, 20 users | Study C | `data/halumem/HaluMem-Medium.jsonl` |
| 2018 Wikipedia (21M 100-word passages) + E5 flat index | retrieval | `data/wiki-18/` |

## 4. Running

`scripts/run_all.sh` runs everything phase by phase. It starts and stops the model
servers, and it stops the retriever while a 70B-class judge needs all four GPUs:

```bash
bash scripts/run_all.sh                     # phases A0 A1 A2 A3 A4 B1 B2 C1 C2 V1
PHASES="B1 B2" bash scripts/run_all.sh      # only Study B
```

Every stage appends to its log and skips finished work. Every model and retrieval request
is cached in `work/llm_cache.sqlite`. A rerun after an interruption therefore continues
where it stopped, and rerunning an analysis costs nothing.

### Step by step

The servers each step needs are given in brackets. Start them with
`bash scripts/launch_models.sh start gen|judge|judge_cross` and
`bash scripts/launch_retriever.sh`.

```bash
# Study A
python -m airpilot a-prepare            # [judge]  questions, items, HotpotQA sub-questions
python -m airpilot a-paraphrase         # [judge]  two paraphrases per item
python -m airpilot a-match              # [-]      storage in D (matching rule, Appendix C.4)
python -m airpilot a-probes             # [gen]    9 probe samples per item and model
python -m airpilot a-run                # [gen + retriever]  5 systems, with forced candidates
python -m airpilot judge --study a      # [judge]  probe answers and system answers
python -m airpilot a-variants           # [-]      storage-failure variants (Appendix C.5)
python -m airpilot a-run --variants     # [gen + retriever]
python -m airpilot judge --study a      # [judge]
python -m airpilot judge --judge judge_cross --study a   # [judge_cross]  Section S7.3
python -m airpilot a-analyze            # Tables 11, 12, C2, C3, S11, Eq. (9)

# Study B
python -m airpilot b-run                # [gen + retriever]  PopQA, k ∈ {0,1,2,3,5,7,10,15,20}
python -m airpilot judge --study b      # [judge]
python -m airpilot b-analyze            # Table C4, Fig. 7(a), Table S13(a)

# Study C (OPENAI_API_KEY; MEMOS_URL / MEMOS_KEY)
python -m airpilot c-run                # Mem0, MemOS, Mem0 with the extractor switched at mid-run
python -m airpilot c-label              # label every stored entry after every session
python -m airpilot c-qa                 # storage / access / utilization per question
python -m airpilot c-analyze            # Table 13, Table C5, Fig. 7(b, c), Table S13(b)

# Validation
python -m airpilot validation-export    # [gen + retriever]  samples for two annotators
#   ... annotate work/annotation/*.csv (docs/annotation.md) ...
python -m airpilot validation-score     # Tables C6, S10; gold-answer audit
python -m airpilot a-robustness         # Table S12, two-stage bootstrap (Section S7.4)
python -m airpilot report               # results/REPORT.md
```

`a-run --systems rag sr1_base --limit 50` runs a subset, which is useful as a first
check of a new setup.

## 5. What is implemented, and where

| Article | Module |
|---|---|
| Definition 2, Proposition 1, Eqs. (6)–(9) | `airpilot/core/decomposition.py` |
| Proposition 3, Eqs. (10)–(11) and the grid fit | `airpilot/core/depth.py` |
| Proposition 5, Eqs. (18)–(19) and the estimators of Appendix C.6 | `airpilot/core/contamination.py` |
| Agreement, κ, false-positive and false-negative rates, PPV/NPV | `airpilot/core/stats.py` |
| Prompts (Appendix C.2–C.3, Search-R1 template) | `airpilot/prompts.py` |
| Closed-book, one-shot RAG, Search-R1 rollout, ReAct agent | `airpilot/systems.py` |
| Matching rules (Appendix C.4) and the corpus index | `airpilot/corpus.py` |
| Abstention detection, normalization, exact match | `airpilot/text.py` |
| Study A / B / C pipelines | `airpilot/study_a`, `airpilot/study_b`, `airpilot/study_c` |
| Annotation samples and scoring | `airpilot/validation` |

**Labeling rules** follow Appendix C:

* An item is stored in D if a corpus passage has the same normalized title as its
  supporting paragraph and either recalls at least half of the paragraph's tokens or
  contains its answer.
* An item is stored in θ if at least 3 of 9 probe answers are judged correct (three forms,
  three samples each, temperature 0.7). Probes run separately for each parameter set.
* An item is available if it is stored in θ or a matched passage is among the documents
  returned by any read action.
* Storage is evaluated over the sources each system can read.
* Every abstention gets a forced candidate answer: the same trajectory is replayed, with
  the final instruction *"You must give your best answer; do not answer unknown."*

**Search-R1** uses the released prompt template and tag protocol. Up to four searches
return three passages each, formatted as in Search-R1's rollout code. A search issued after
the budget is used up receives an empty `<information>` block, as in the original rollout.
Decoding is greedy.

**Choices this release makes explicit.** The article does not fix the wording of every
prompt. The closed-book, one-shot RAG, ReAct, paraphrase, memory-answer and memory-labeling
prompts are this release's defaults. They are all in `airpilot/prompts.py`; if your own
runs used different wording, edit them there before running.

## 6. Configuration

Everything is set in `configs/default.yaml`: model names and endpoints, paths, ζ, the
depth grid, bootstrap sizes and the Study C models. Any value can be overridden on the
command line:

```bash
python -m airpilot --set study_a.zeta=4 --set llm.max_workers=64 a-analyze
python -m airpilot --config configs/my_cluster.yaml a-run
```

## 7. Outputs and logs

```
work/
  study_a/questions.jsonl          questions, items (sub-question, answer, supporting paragraph)
  study_a/matches.jsonl            matched and removable corpus passages per item
  study_a/probe_forms.jsonl        original sub-question + two paraphrases
  study_a/probes/<model>.jsonl     nine probe answers per item
  study_a/runs/<system>[__variants].jsonl   trajectories: answer, abstention, candidate,
                                   passages of every read, search queries, generated text
  study_a/variants.jsonl           removed items and excluded passages per variant
  judgments/<judge>.jsonl          one verdict per (question, gold answers, prediction)
  study_b/runs.jsonl               top-20 passages and the answer at every depth
  study_c/<run>/<user>/            snapshots.jsonl (store after every session), operations.jsonl, qa.jsonl
  study_c/labels/<run>.jsonl       label of every entry after every session
  study_c/qa_labels/<run>.jsonl    event per question
  annotation/*.csv                 validation samples
results/
  study_a/, study_b/, study_c/, validation/   tables (.md, .csv, .json)
  figures/                         fig7a_depth, fig7b_contamination, fig7c_switch (.pdf, .png)
  REPORT.md
```

## 8. Things to check on a new setup

* **MemOS listing endpoint.** HaluMem's script uses only `/product/add` and
  `/product/search`. Listing all memories after every session uses
  `study_c.memos.get_all_path` (default `/product/get_all`). Confirm the path and payload
  against your MemOS server; the parser accepts any response that contains entries with
  `id` and `memory`.
* **Mem0 version.** The adapter targets `mem0ai==1.0.0`. Later releases moved entity ids
  into a `filters` argument; the adapter falls back to that form automatically.
* **GPU plan.** `scripts/launch_models.sh` reads `GEN_GPUS`, `JUDGE_GPUS`, `JUDGE_TP` and
  `MAX_LEN` from the environment. `SHARE_GPU=0` keeps `run_all.sh` from stopping a
  retriever that runs elsewhere.
* **Gated models.** Llama-3.1-70B-Instruct needs a Hugging Face token (`HF_TOKEN`).

## 9. Repository layout

```
airpilot/            package (core/, data/, study_a/, study_b/, study_c/, validation/)
configs/default.yaml configuration
scripts/             download, model and retriever servers, full run
docs/annotation.md   guide for the two annotators
tests/               unit tests and the end-to-end smoke test
```

## License

MIT (see `LICENSE`). The datasets, checkpoints and corpus are under their own licenses.
HaluMem in particular is CC BY-NC-ND 4.0.

## Citation

```bibtex
@article{readwritememory_survey,
  title  = {Read--Write Memory for Hallucination Mitigation: A Survey of Retrieval-Augmented Generation,
            Agentic Search, and Agent Memory through a Unified Decomposition of Answer Errors},
  author = {Anonymous},
  note   = {Under review},
  year   = {2026}
}
```
