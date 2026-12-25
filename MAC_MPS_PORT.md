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

## Validation

Validation was performed on an Apple M1 Pro with MPS enabled.

### Component Tests

- PyTorch MPS tensor operation: passed.
- DPR checkpoint loading: passed.
- DPR clue retrieval for a one-clue smoke test: passed.
- ByT5 reranker loading and clue/answer scoring: passed.
- `.puz` puzzle parsing: passed.
- Repository sample puzzle: parsed as 15 x 15 with 35 Across and 41 Down clues.

### End-to-End Sample Puzzle

The repository sample `solver/Mar2321.puz` was solved with reduced candidate and iteration settings:

- Maximum candidates: 5,000
- Belief-propagation iterations: 3
- Iterative-improvement steps: 1
- Device: MPS

Results:

- Letters correct: 184 / 185
- Letter accuracy: 99.46%
- Words correct: 74 / 76
- Word accuracy: 97.37%

## Remaining Considerations

- MPS support is intended for inference. Training and distributed CUDA workflows remain NVIDIA-specific.
- Performance and memory behavior may vary across Apple Silicon models and Mac configurations.
- An M5 MacBook Pro should follow the same MPS path and may provide more memory bandwidth and GPU performance than the validated M1 Pro.
