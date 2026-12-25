# macOS MPS Port

This document summarizes the local changes made to run the Berkeley Crossword Solver on Apple Silicon through PyTorch MPS.

## Runtime Changes

- Added CUDA, MPS, and CPU device selection in `models.py`.
- Updated the ByT5 reranker to use the selected device.
- Updated the GPT-2 segmenter in `segment_fill.py` to use MPS tensors and models.
- Updated DPR query tensor placement in `DPR/dense_retriever.py`.
- Updated DPR GPU setup in `DPR/dpr/options.py` to prefer CUDA, then MPS, then CPU.
- Added macOS OpenMP compatibility environment defaults in `models.py` and `segment_fill.py`.
- Replaced legacy `transformers3` imports in `DPR/dpr/models/hf_models.py` with compatible modern Transformers imports.
- Configured Hugging Face encoder models in `DPR/dpr/models/hf_models.py` to return legacy tuple outputs expected by DPR.

## Environment Setup

The local setup used:

- Python 3.8
- Repo-local `.venv`
- PyTorch 2.4.1
- Apple MPS
- FAISS CPU 1.8.0
- Transformers 4.46.3

Native package builds used the installed Apple SDK and libc++ flags.

## Optional ModernBERT DPR Encoder

The DPR implementation now supports `hf_modernbert` alongside `hf_bert`. It is not a drop-in replacement for the existing DPR checkpoint: ModernBERT uses a different architecture and must have an equivalent crossword-fine-tuned DPR checkpoint and rebuilt answer embeddings.

For a ModernBERT checkpoint, run BCS with:

```bash
export BCS_DPR_ENCODER_MODEL=hf_modernbert
export BCS_DPR_PRETRAINED_MODEL=answerdotai/ModernBERT-base
export BCS_DPR_MODEL_FILE=/path/to/modernbert-dpr-biencoder.bin
export BCS_DPR_WORDLIST_FILE=/path/to/wordlist.tsv
export BCS_DPR_EMBEDDINGS=/path/to/embeddings/embeddings.json_* 
```

The encoder uses mean pooling over non-padding token states and an optional DPR projection. The existing BERT checkpoint remains the default and requires no environment variables.

A verified implementation prerequisite is Transformers 4.48 or newer. The local ModernBERT validation environment used Transformers 4.57.6 and PyTorch 2.4.1 on MPS.

## Validation and Experiment Log

Validation was performed on an Apple M1 Pro with MPS enabled.

### MPS Port Validation

- PyTorch MPS tensor operation: passed.
- DPR checkpoint loading: passed.
- One-clue DPR retrieval: passed.
- ByT5 reranker loading and clue/answer scoring: passed.
- `.puz` parsing: passed.
- The repository's Mar 23 sample parsed as a 15 x 15 puzzle with 35 Across and 41 Down clues.

### End-to-End Mar 23 Puzzle

At 5,000 candidates, 3 BP iterations, and 1 iterative-improvement pass:

- Letter accuracy: 184 / 185
- Word accuracy: 74 / 76
- The final result was not caused by the new sparse features or ColBERT, neither of which was proven in an isolated baseline/ablated comparison.

One final mismatch was traced to missing candidate recall:

- Gold: `EXTRACHARGE` at 60-Across
- Gold: `ALI` at 63-Down
- Both gold answers were absent from the 5,000-candidate DPR list.
- Final prediction: `EXTRACHERGE` and `ELI`

### Second NYT Puzzle

Source: `doshea/nyt_crosswords`, puzzle `2018-03-09`.

At 5,000 candidates, 3 BP iterations, and 1 iterative-improvement pass:

- Greedy grid: 195 / 195 letters and 70 / 70 words
- Final reranker: no applied edits
- Final accuracy: 100% letters and 100% words

This is a successful second example, but it is not an ablation or a general accuracy estimate.

## Sparse Linguistic Feature Attempts

The following static candidate features were added to the cost of DPR candidates:

- Dictionary membership
- Meaningful-period and explicit abbreviation clues
- Dr.Fill-style excluded period phrases
- Short-answer/abbreviation compatibility
- Fill-in-the-blank indicators
- Prefix/suffix construction cues
- Exact-clue and answer-frequency indexes
- Optional n-gram clue history
- Wordsegment segmentability

They are hand-tuned rather than learned. Static weights include values such as `-0.25` for exact clue matches and `+0.35` for segmentability failure.

### What the feature attempts did

- Abbreviation detection unit tests passed.
- Exact clue, answer-frequency, and n-gram index files were generated from the 6,420,790-row training split.
- The 361,458-row validation split was not used to build those indexes.
- `wordsegment` could repair `EXTRACHERGE` to `EXTRACHARGE` in isolation.
- On the Mar 23 solve, segmentability did not change the greedy grid: it remained 182/185 letters and 72/76 words before reranking.
- The reranker did not show an applied edit in the captured segmentability comparison.
- No controlled multi-puzzle improvement was measured.

## ColBERT Attempt

Official `colbert-ai==0.2.22` was installed and `colbert-ir/colbertv2.0` was downloaded.

- The package loaded correctly enough to produce real candidate MaxSim scores.
- Apple build of the native `segmented_maxsim_cpp` extension failed with missing C++ headers.
- The implementation used a pure-Python/Torch fallback instead of ColBERT's native extension.
- ColBERT reranked the 500-candidate Mar 23 list on CPU with the rest of BCS on MPS.
- Greedy result: 178/185 letters and 67/76 words.
- This was worse than the 5,000-candidate baseline and cannot be treated as a controlled comparison because candidate counts differed.

ColBERT was not domain-tuned for crossword clues and remains disabled by default.

## CrosswordQA Fine-Tuning Attempt

A 100k-training-row data preparation script was started:

- 6,420,790 training rows were available.
- 361,458 validation rows were available.
- Validation clues were excluded from feature construction.
- Official ColBERT training requires CUDA/GPU resources and native training dependencies.
- The current M1 Mac has no NVIDIA GPU and was therefore not a valid fine-tuning environment.
- The slow hard-negative builder was stopped before completion.
- No fine-tuned ColBERT checkpoint was produced.

## Honest Conclusion

- MPS porting works for inference.
- The sparse features, wordsegment repair, and ColBERT experiment have implementation and unit evidence, but no demonstrated crossword accuracy improvement.
- Candidate recall and controlled ablations are the required next work.
- ColBERT and domain fine-tuning should remain disabled until tested on a CUDA host with separate train, validation, and test puzzles.
