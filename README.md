# Gemma 4 TimeFrame Labeler

A CLAMS app that assigns a new normalized label to each matching input
`TimeFrame` using a [Gemma 4](https://huggingface.co/google/gemma-4-E4B-it)
vision-language model, run with [llama.cpp](https://github.com/ggml-org/llama.cpp)
from a GGUF file (`ClamsGGUFPromptableApp`, experimental backend).

For each processed input `TimeFrame`, the app writes at most one output
`TimeFrame` with the source `targets` and `representatives` (view-qualified
when referencing another view), the normalized `label`, and `origins` pointing
to the source `TimeFrame` ID.

## Frame cap

All frames sampled from a `TimeFrame` are sent in a single prompt so the model
returns one label per `TimeFrame`. When a `TimeFrame` yields more than
`maxImagesPerPrompt` frames (default `30`), the app keeps the first
`maxImagesPerPrompt` frames, discards the rest, and logs a warning. The
`imagesPerPromptMode` parameter is ignored.

## Normalization and `labelSet`

Every model response and every `labelSet` entry is normalized by stripping
leading and trailing whitespace and punctuation, lowercasing, and replacing
each run of internal whitespace with a single dash (for example,
`"Lower Third."` becomes `lower-third`).

- When `labelSet` is given, responses outside the normalized set are dropped
  and no output `TimeFrame` is written for that input. Output view `labelset`
  metadata records the normalized `labelSet`.
- When `labelSet` is empty, the normalized response is used as the label (empty
  normalized labels are dropped). Output view `labelset` metadata records the
  sorted unique labels written in the view.

The canonical user-facing documentation (description, parameters, I/O specs,
model list, GPU memory estimates) lives in [`metadata.py`](metadata.py),
rendered at the [CLAMS App Directory](https://apps.clams.ai).
For general CLAMS app usage, see the
[CLAMS App Manual](https://apps.clams.ai/clamsapp).

## System requirements

- The `llama-server` executable from llama.cpp, recent enough for Gemma 4
  (included in the container image).
- GPU memory for the selected `model`; see [`metadata.py`](metadata.py).
- `ffmpeg` (used by `mmif-python[cv]` for video frame extraction).
- In the container, mount a volume at `/cache` to persist downloaded models
  and compiled CUDA kernels.

## llama-server settings

The app sets `LLAMA_ARG_UBATCH=2048` and `LLAMA_ARG_N_PARALLEL=1` via
`LLAMA_ARGS` in [`app.py`](app.py). Override any setting with llama.cpp's
`LLAMA_ARG_*` environment variables (for example `LLAMA_ARG_CTX_SIZE=32768`);
the environment takes precedence over the app's values.
