"""
Gemma 4 TimeFrame Labeler CLAMS app (prototype, experimental backend).

Assigns a new normalized label to each matching input TimeFrame with a Gemma 4
vision-language model from a GGUF file (``ClamsGGUFPromptableApp``). The
``model`` parameter picks the size and quantization (see metadata.py).

All sampled frames for a TimeFrame are sent in one prompt and yield one label.
Frames beyond ``maxImagesPerPrompt`` are discarded (first frames kept) rather
than split into chunks; ``imagesPerPromptMode`` is ignored.

Gemma's reasoning block (``<|channel>thought ... <channel|>``) is stripped
before normalizing the label.
"""

import argparse
import logging
import re
import unicodedata
from typing import List, Optional, Sequence, Tuple

from clams import Restifier
from clams.app import ClamsGGUFPromptableApp, PromptTask
from mmif import Mmif, View, Annotation, AnnotationTypes, DocumentTypes
from mmif.utils import video_document_helper as vdh

from metadata import GEMMA4_FILES

_RAW_RESPONSE_LOG_TRUNCATE = 200
# Gemma 4's reasoning block, as llama-server returns it with
# ``--reasoning-format none``
_THOUGHT_OPEN = '<|channel>thought'
_THOUGHT_CLOSE = '<channel|>'
_INTERNAL_WS_RE = re.compile(r'\s+')


def _is_edge_trim_char(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith('P')


def normalize_label(text: str) -> str:
    """
    Normalize a label or raw model response:
    strip leading/trailing whitespace and punctuation, lowercase, and replace
    each run of internal whitespace with a single dash.
    """
    start = 0
    end = len(text)
    while start < end and _is_edge_trim_char(text[start]):
        start += 1
    while end > start and _is_edge_trim_char(text[end - 1]):
        end -= 1
    trimmed = text[start:end].lower()
    return _INTERNAL_WS_RE.sub('-', trimmed)


def normalize_label_set(raw_labels: Sequence[str]) -> List[str]:
    """
    Normalize ``labelSet`` entries while preserving order and removing
    duplicates. Raises ValueError if non-empty input normalizes to empty.
    """
    raw_list = list(raw_labels or [])
    normalized: List[str] = []
    seen = set()
    for entry in raw_list:
        label = normalize_label(entry)
        if label and label not in seen:
            seen.add(label)
            normalized.append(label)
    if raw_list and not normalized:
        raise ValueError(
            "`labelSet` contained no usable labels after normalization.")
    return normalized


def qualify_ref(ref: str, source_view_id: Optional[str]) -> str:
    if ':' in ref or not source_view_id:
        return ref
    return f'{source_view_id}:{ref}'


def qualify_refs(refs: Sequence[str],
                 source_view_id: Optional[str]) -> List[str]:
    return [qualify_ref(r, source_view_id) for r in refs]


def build_timeframe_properties(source_tf: Annotation, label: str) -> dict:
    """
    Build output TimeFrame properties copied from ``source_tf`` with the new
    ``label`` and ``origins`` pointing to the source TimeFrame ID.
    """
    source_view_id = getattr(source_tf, 'parent', None)
    props = {
        'label': label,
        'origins': [qualify_ref(source_tf.id, source_view_id)],
    }
    targets = source_tf.get_property('targets')
    if targets is not None:
        props['targets'] = qualify_refs(targets, source_view_id)
    representatives = source_tf.get_property('representatives')
    if representatives is not None:
        props['representatives'] = qualify_refs(
            representatives, source_view_id)
    return props


class Gemma4TimeframeLabeler(ClamsGGUFPromptableApp):

    # the GGUF files of each model id in ``analyzer_versions``
    MODEL_FILES = GEMMA4_FILES
    # UBATCH: room for an image's full token budget (up to 1,120);
    # N_PARALLEL: one slot, as the SDK recommends
    LLAMA_ARGS = {'LLAMA_ARG_UBATCH': '2048', 'LLAMA_ARG_N_PARALLEL': '1'}

    def _appmetadata(self):
        pass

    @staticmethod
    def _validate_prompt(raw_prompt) -> List[str]:
        if raw_prompt is None:
            raise ValueError("The `prompt` parameter is required.")
        if isinstance(raw_prompt, str):
            prompt = [raw_prompt]
        else:
            prompt = list(raw_prompt)
        if not prompt or not any(turn.strip() for turn in prompt):
            raise ValueError("The `prompt` parameter must not be empty.")
        return prompt

    def _cap_task_images(self, tf: Annotation, images: list,
                         max_images: int) -> list:
        if max_images > 0 and len(images) > max_images:
            self.logger.warning(
                f"TF={tf.id} yielded {len(images)} frames, exceeding "
                f"maxImagesPerPrompt={max_images}; keeping the first "
                f"{max_images} frames and discarding the rest.")
            return images[:max_images]
        return images

    def _parse_responses(
        self,
        source_tfs: Sequence[Annotation],
        raw_responses: Sequence[str],
        allowed_labels: Sequence[str],
        max_new_tokens: int,
    ) -> List[Tuple[Annotation, str]]:
        allowed_set = set(allowed_labels)
        accepted: List[Tuple[Annotation, str]] = []
        for i, (source_tf, raw) in enumerate(zip(source_tfs, raw_responses)):
            task_desc = f"task[{i}]: TF={source_tf.id}"
            text, trace = self.split_tagged_reasoning_trace(
                raw, open_tag=_THOUGHT_OPEN, close_tag=_THOUGHT_CLOSE)
            if raw.lstrip().startswith(_THOUGHT_OPEN) and trace is None:
                self.logger.warning(
                    f"  {task_desc} produced no label: the reasoning trace "
                    f"overran maxNewTokens (={max_new_tokens}) without "
                    f"terminating; skipping. Raise maxNewTokens.")
                continue
            truncated = repr(text)
            if len(truncated) > _RAW_RESPONSE_LOG_TRUNCATE:
                truncated = truncated[:_RAW_RESPONSE_LOG_TRUNCATE] + '...'
            label = normalize_label(text)
            self.logger.debug(
                f"  {task_desc} response: {truncated} -> label: {label!r}")
            if not label:
                self.logger.warning(
                    f"  {task_desc} normalized to an empty label; skipping.")
                continue
            if allowed_set and label not in allowed_set:
                self.logger.warning(
                    f"  {task_desc} label {label!r} is not in labelSet; "
                    f"dropping.")
                continue
            accepted.append((source_tf, label))
        return accepted

    @staticmethod
    def _annotate_timeframes(
        new_view: View,
        accepted: Sequence[Tuple[Annotation, str]],
        allowed_labels: Sequence[str],
    ) -> None:
        if allowed_labels:
            labelset = list(allowed_labels)
        else:
            labelset = sorted({label for _, label in accepted})
        new_view.new_contain(AnnotationTypes.TimeFrame, labelset=labelset)
        for source_tf, label in accepted:
            new_view.new_annotation(
                AnnotationTypes.TimeFrame,
                **build_timeframe_properties(source_tf, label))

    def _annotate(self, mmif: Mmif, **parameters) -> Mmif:
        self.logger.debug(f"Annotating with parameters: {parameters}")

        prompt = self._validate_prompt(parameters.get('prompt'))
        allowed_labels = normalize_label_set(parameters.get('labelSet') or [])
        system_prompt: str = parameters['systemPrompt']
        prompt_mode: str = parameters['promptMode']
        max_images: int = int(parameters['maxImagesPerPrompt'])
        use_reasoning: bool = bool(parameters['useReasoning'])
        tflabels_of_interest: List[str] = list(
            parameters.get('tfLabels') or [])
        tflabels_to_ignore: List[str] = list(
            parameters.get('tfLabelIgnore') or [])
        gen_params = dict(
            max_new_tokens=parameters['maxNewTokens'],
            temperature=parameters['temperature'],
            top_p=parameters['topP'],
            top_k=parameters['topK'],
            # drives the template's enable_thinking switch
            use_reasoning=use_reasoning,
        )

        if not mmif.get_documents_by_type(DocumentTypes.VideoDocument):
            raise ValueError(
                "Gemma 4 TimeFrame Labeler requires a VideoDocument input.")

        # start (or reuse) the server of the chosen family member
        self.load_model(parameters['model'])

        new_view: View = mmif.new_view()
        self.sign_view(new_view, parameters)

        # One prompt and one label per TimeFrame. Frames beyond
        # maxImagesPerPrompt are discarded; imagesPerPromptMode is ignored.
        source_tfs: List[Annotation] = []
        tasks: List[PromptTask] = []
        for tf, images, tp_ids in vdh.iter_timeframe_images(
                mmif, new_view, tflabels_of_interest, tflabels_to_ignore,
                as_PIL=True):
            capped = self._cap_task_images(tf, images, max_images)
            source_tfs.append(tf)
            tasks.append(
                PromptTask(images=capped, origins=tp_ids[:len(capped)],
                           source=tf.id))

        if not tasks:
            self.logger.warning(
                "No matching TimeFrames yielded any sampled frames; "
                "nothing to process.")
            new_view.new_contain(
                AnnotationTypes.TimeFrame, labelset=list(allowed_labels))
            return mmif

        raw_responses: List[str] = self.generate_batched(
            prompt=prompt,
            system_prompt=system_prompt,
            images=[task.images for task in tasks],
            prompt_mode=prompt_mode,
            **gen_params)

        accepted = self._parse_responses(
            source_tfs, raw_responses, allowed_labels,
            parameters['maxNewTokens'])
        self._annotate_timeframes(new_view, accepted, allowed_labels)
        return mmif


def get_app():
    return Gemma4TimeframeLabeler()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", action="store", default="5000",
                        help="set port to listen")
    parser.add_argument("--production", action="store_true",
                        help="run gunicorn server")
    parsed_args = parser.parse_args()

    app = get_app()
    http_app = Restifier(app, port=int(parsed_args.port))
    if parsed_args.production:
        http_app.serve_production()
    else:
        app.logger.setLevel(logging.DEBUG)
        http_app.run()
