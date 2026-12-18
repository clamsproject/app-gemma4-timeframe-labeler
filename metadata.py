"""
The purpose of this file is to define the metadata of the app with minimal
imports.

DO NOT CHANGE the name of the file
"""

from mmif import DocumentTypes, AnnotationTypes

from clams.app import ClamsApp, ClamsGGUFPromptableApp
from clams.appmetadata import AppMetadata


# ----------------------------------------------------------------------------
# Gemma 4 GGUF family (llama.cpp backend, experimental)
# ----------------------------------------------------------------------------
# The instruction-tuned Gemma 4 GGUFs of ggml-org: five sizes, each at
# BF16, Q8_0 and Q4_0. Each repository holds two mmproj files and several
# draft models, so ``GEMMA4_FILES`` names the files of each model id; BF16
# variants use the BF16 projector, the others the Q8_0 one.
#
#   size       weights + mmproj (GB)
#              Q4_0     Q8_0     BF16
#   E2B         3.4      5.5     10.3
#   E4B         5.2      8.6     16.0
#   12B         7.4     12.8     24.0
#   26B-A4B    15.4     27.7     51.7    (mixture of experts, 4B active)
#   31B        18.8     33.5     62.6
#
# Revisions pinned to each repository's main-branch HEAD as of 2026-11-06,
# the same as app-gemma4-timeframe-captioner.
_REVISIONS = {
    'E2B': '6938c58',
    'E4B': 'a69f018',
    '12B': '790d826',
    '26B-A4B': '9cf8c8d',
    '31B': '3d47a7e',
}
_QUANTS = ('Q8_0', 'Q4_0', 'BF16')

GEMMA4_FAMILY = {
    f'ggml-org/gemma-4-{size}-it-GGUF:{quant}': rev
    for size, rev in _REVISIONS.items() for quant in _QUANTS
}
GEMMA4_FILES = {
    f'ggml-org/gemma-4-{size}-it-GGUF:{quant}': {
        'model': f'gemma-4-{size}-it-{quant}.gguf',
        'mmproj': (f'mmproj-gemma-4-{size}-it-BF16.gguf' if quant == 'BF16'
                   else f'mmproj-gemma-4-{size}-it-Q8_0.gguf'),
    }
    for size in _REVISIONS for quant in _QUANTS
}

DEFAULT_MODEL = 'ggml-org/gemma-4-E4B-it-GGUF:Q8_0'
DEFAULT_MAX_IMAGES_PER_PROMPT = 30


# DO NOT CHANGE the function name
def appmetadata() -> AppMetadata:
    metadata = AppMetadata(
        name="Gemma 4 TimeFrame Labeler",
        description=(
            "Assigns a new normalized label to each matching input TimeFrame "
            "using a Gemma 4 vision-language model run with llama.cpp from a "
            "GGUF file (experimental llama.cpp backend). All frames sampled "
            "from a TimeFrame are sent in a single prompt and yield one "
            "label. When a TimeFrame yields more than `maxImagesPerPrompt` "
            "frames (default 30), frames beyond that cap are discarded (the "
            "first `maxImagesPerPrompt` frames are kept) and a warning is "
            "logged; `imagesPerPromptMode` is ignored. Every model response "
            "and `labelSet` entry is normalized by stripping leading and "
            "trailing whitespace and punctuation, lowercasing, and replacing "
            "each run of internal whitespace with a single dash. When "
            "`labelSet` is given, responses outside the normalized set are "
            "dropped and no output TimeFrame is written for that input; when "
            "`labelSet` is empty, the normalized response is used as the "
            "label. Output view `labelset` metadata records the normalized "
            "`labelSet` when provided, or all labels produced in the view "
            "otherwise. The `prompt` parameter is required. A `model` "
            "runtime parameter selects the Gemma 4 size and quantization "
            "(default `ggml-org/gemma-4-E4B-it-GGUF:Q8_0`); see metadata.py "
            "for GPU memory requirements. The app runs its own llama-server "
            "process and needs the `llama-server` executable (included in "
            "the container image)."),
        app_license="Apache 2.0",
        identifier="gemma4-timeframe-labeler",
        url="https://github.com/clamsproject/app-gemma4-timeframe-labeler",
        analyzer_versions=GEMMA4_FAMILY,
        analyzer_license="Apache 2.0",
        # est_min = the smallest variant (E2B:Q4_0); est_typ = the default
        # (E4B:Q8_0), weights + projector + a modest context
        est_gpu_mem_min=4500,
        est_gpu_mem_typ=10000,
    )

    metadata.add_input(DocumentTypes.VideoDocument)
    in_tf = metadata.add_input(
        AnnotationTypes.TimeFrame, representatives='?', label='*',
        targets='?')
    in_tf.add_description(
        'TimeFrame annotations selecting which video segments to label. '
        'Frame selection within each segment is controlled by the universal '
        '`tfSamplingMode` parameter (see SDK docs). Filter by label with the '
        '`tfLabels` and `tfLabelIgnore` parameters.')

    out_tf = metadata.add_output(
        AnnotationTypes.TimeFrame, label='*', targets='?',
        representatives='?', origins='*', labelset='*')
    out_tf.add_description(
        'One TimeFrame annotation per accepted input TimeFrame, with the '
        'same `targets` and `representatives` as the source TimeFrame '
        '(view-qualified when referencing another view), the new normalized '
        '`label`, and `origins` containing the source TimeFrame ID. '
        'View `contains` metadata records `labelset` as the normalized '
        '`labelSet` when provided, or the sorted unique labels written in '
        'the view when `labelSet` is empty.')
    out_tp = metadata.add_output(
        AnnotationTypes.TimePoint, timeUnit='milliseconds', timePoint='*')
    out_tp.add_description(
        'Optional output. Newly-created TimePoint annotations for images '
        'sampled from a TimeFrame interval without an existing backing '
        'TimePoint (see `tfSamplingMode`).')

    metadata.add_parameter(
        name='tfLabels', type='string', default=[], multivalued=True,
        description=(
            'Label(s) of input TimeFrame annotations to label. By default '
            '(`[]`), all TimeFrames are processed regardless of label. When '
            'set, TimeFrames without a label are not processed.'))
    metadata.add_parameter(
        name='tfLabelIgnore', type='string', default=[], multivalued=True,
        description=(
            'Label(s) of input TimeFrame annotations to leave out, applied '
            'after `tfLabels`. TimeFrames without a label are never dropped '
            'by this list.'))
    metadata.add_parameter(
        name='labelSet', type='string', default=[], multivalued=True,
        description=(
            'Optional list of allowed output labels. Each entry is '
            'normalized (strip leading/trailing whitespace and punctuation, '
            'lowercase, collapse internal whitespace runs to a single dash). '
            'When set, responses outside the normalized set are dropped and '
            'no TimeFrame is written for that input. When empty, the '
            'normalized model response is kept as the label.'))

    ClamsGGUFPromptableApp.inject_promptable_parameters(metadata)
    for p in metadata.parameters:
        if p.name == 'model':
            # multi-member family: the SDK leaves default=None; pin the
            # recommended pick so callers can omit `model`
            p.default = DEFAULT_MODEL
        elif p.name == 'prompt':
            p.default = None
            p.description = (
                'Required instruction sent to the model for labeling each '
                'TimeFrame. Must be non-empty.')
        elif p.name == 'systemPrompt':
            p.default = (
                'Respond with only the label. Do not add explanation, '
                'Markdown, quotes, or extra text.')
        elif p.name == 'maxNewTokens':
            # 64 suits short single-label output on the non-reasoning path;
            # raise this substantially if useReasoning=true
            p.default = 64
        elif p.name == 'maxImagesPerPrompt':
            p.default = DEFAULT_MAX_IMAGES_PER_PROMPT
            p.description = (
                'Maximum number of sampled frames sent in the single prompt '
                'for one TimeFrame. Frames beyond this limit are discarded '
                '(the first `maxImagesPerPrompt` frames are kept) and a '
                'warning is logged. TimeFrames are never split into multiple '
                'prompts or outputs. Set to 0 to disable the cap.')
        elif p.name == 'imagesPerPromptMode':
            p.description = (
                'Ignored by this app. Each TimeFrame is always sent as a '
                'single prompt, and frames beyond `maxImagesPerPrompt` are '
                'discarded.')

    return metadata


# DO NOT CHANGE the main block
if __name__ == '__main__':
    import sys
    metadata = appmetadata()
    for param in ClamsApp.universal_parameters:
        metadata.add_parameter(**param)
    sys.stdout.write(metadata.jsonify(pretty=True))
