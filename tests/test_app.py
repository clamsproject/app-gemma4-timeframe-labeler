import importlib.util
import logging
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from mmif import AnnotationTypes, Document, DocumentTypes, Mmif

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _ensure_clams_stub() -> None:
    if importlib.util.find_spec('clams') is not None:
        return

    clams_mod = types.ModuleType('clams')
    app_mod = types.ModuleType('clams.app')
    meta_mod = types.ModuleType('clams.appmetadata')

    class _Restifier:
        def __init__(self, *args, **kwargs):
            pass

    class _ClamsApp:
        universal_parameters = []

        def __init__(self):
            self.logger = logging.getLogger('test.clams')

        def sign_view(self, view, parameters):
            view.metadata.app = 'gemma4-timeframe-labeler'
            view.metadata.parameters = dict(parameters)

    class _PromptTask:
        def __init__(self, images, origins, source):
            self.images = images
            self.origins = origins
            self.source = source

    class _ClamsGGUFPromptableApp(_ClamsApp):
        @staticmethod
        def inject_promptable_parameters(metadata):
            pass

        @staticmethod
        def split_tagged_reasoning_trace(raw, open_tag, close_tag):
            stripped = raw.lstrip()
            if not stripped.startswith(open_tag):
                return raw, None
            end = stripped.find(close_tag, len(open_tag))
            if end == -1:
                return '', None
            trace = stripped[len(open_tag):end].strip()
            text = stripped[end + len(close_tag):].strip()
            return text, trace

        def load_model(self, model_id):
            pass

        def generate_batched(self, **kwargs):
            return []

    class _AppMetadata:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.parameters = []

    clams_mod.Restifier = _Restifier
    clams_mod.app = app_mod
    app_mod.ClamsApp = _ClamsApp
    app_mod.ClamsGGUFPromptableApp = _ClamsGGUFPromptableApp
    app_mod.PromptTask = _PromptTask
    meta_mod.AppMetadata = _AppMetadata

    sys.modules['clams'] = clams_mod
    sys.modules['clams.app'] = app_mod
    sys.modules['clams.appmetadata'] = meta_mod


_ensure_clams_stub()

import app as labeler_app  # noqa: E402


def _make_mmif_with_tfs(tf_specs, include_video=True):
    mmif = Mmif(validate=False)
    if include_video:
        vd = Document({
            '@type': str(DocumentTypes.VideoDocument),
            'properties': {
                'id': 'd1',
                'mime': 'video/mp4',
                'location': 'file:///tmp/fake.mp4',
            },
        })
        mmif.add_document(vd)
    src_view = mmif.new_view()
    src_view.metadata.app = 'http://apps.clams.ai/swt-detection/v1'
    src_view.new_contain(AnnotationTypes.TimePoint, timeUnit='milliseconds')
    src_view.new_contain(AnnotationTypes.TimeFrame)
    tfs = []
    tp_counter = 0
    for spec in tf_specs:
        tp_ids = []
        for t in spec.get('points', [0, 1000]):
            tp_counter += 1
            tp = src_view.new_annotation(
                AnnotationTypes.TimePoint, timePoint=t)
            tp_ids.append(tp.id)
        props = {'targets': tp_ids, 'label': spec.get('label', 'text overlay')}
        if spec.get('with_rep', True):
            props['representatives'] = [tp_ids[0]]
        tf = src_view.new_annotation(AnnotationTypes.TimeFrame, **props)
        tfs.append(tf)
    return mmif, src_view, tfs


def _base_params(**overrides):
    params = {
        'model': 'ggml-org/gemma-4-E4B-it-GGUF:Q8_0',
        'prompt': ['Classify the segment.'],
        'systemPrompt': 'Respond with only the label.',
        'promptMode': 'turn-taking',
        'maxImagesPerPrompt': 30,
        'imagesPerPromptMode': 'first',
        'useReasoning': False,
        'maxNewTokens': 64,
        'temperature': 0.0,
        'topP': 1.0,
        'topK': 1,
        'tfLabels': [],
        'tfLabelIgnore': [],
        'labelSet': [],
    }
    params.update(overrides)
    return params


@pytest.mark.parametrize('raw,expected', [
    ('Lower Third.', 'lower-third'),
    ('  (News   Anchor!)  ', 'news-anchor'),
    ('UPPER\tCASE\nLabel', 'upper-case-label'),
    ('... ', ''),
    ('', ''),
])
def test_normalize_label(raw, expected):
    assert labeler_app.normalize_label(raw) == expected


def test_normalize_label_set():
    assert labeler_app.normalize_label_set([]) == []
    assert labeler_app.normalize_label_set(
        ['Lower Third.', 'lower third', 'Slate!', '  ']) == [
            'lower-third', 'slate']
    with pytest.raises(ValueError):
        labeler_app.normalize_label_set(['...', '   '])


def test_qualify_ref():
    assert labeler_app.qualify_ref('tp_1', 'v_0') == 'v_0:tp_1'
    assert labeler_app.qualify_ref('v_2:tp_1', 'v_0') == 'v_2:tp_1'


def test_validate_prompt_rejects_empty():
    for bad in (None, '', [], ['   ']):
        with pytest.raises(ValueError):
            labeler_app.Gemma4TimeframeLabeler._validate_prompt(bad)


def test_open_label_set_writes_normalized_tfs_and_labelset():
    mmif, src_view, tfs = _make_mmif_with_tfs([
        {'points': [0, 500, 1000], 'label': 'text overlay'},
        {'points': [2000, 3000], 'label': 'text overlay'},
        {'points': [4000, 5000], 'label': 'text overlay'},
    ])
    fake_iter = [
        (tfs[0], ['img1', 'img2', 'img3'], ['tp1', 'tp2', 'tp3']),
        (tfs[1], ['img4'], ['tp4']),
        (tfs[2], ['img5'], ['tp5']),
    ]
    app = labeler_app.Gemma4TimeframeLabeler()
    with patch.object(labeler_app.vdh, 'iter_timeframe_images',
                      return_value=iter(fake_iter)), \
            patch.object(app, 'load_model'), \
            patch.object(app, 'generate_batched',
                         return_value=['Slate!', 'Lower Third.', '...']) \
            as gen:
        out = app._annotate(mmif, **_base_params())

    # All sampled frames for TF0 stay in a single prompt.
    assert len(gen.call_args.kwargs['images']) == 3
    assert len(gen.call_args.kwargs['images'][0]) == 3

    out_view = out.views[-1]
    contain = out_view.metadata.contains[AnnotationTypes.TimeFrame]
    assert contain['labelset'] == ['lower-third', 'slate']

    out_tfs = list(out_view.get_annotations(AnnotationTypes.TimeFrame))
    assert len(out_tfs) == 2

    assert out_tfs[0].get_property('label') == 'slate'
    assert out_tfs[0].get_property('origins') == [tfs[0].id]
    assert out_tfs[0].get_property('targets') == [
        labeler_app.qualify_ref(tp, src_view.id)
        for tp in tfs[0].get_property('targets')]
    assert out_tfs[0].get_property('representatives') == [
        labeler_app.qualify_ref(tp, src_view.id)
        for tp in tfs[0].get_property('representatives')]

    assert out_tfs[1].get_property('label') == 'lower-third'
    assert out_tfs[1].get_property('origins') == [tfs[1].id]


def test_closed_label_set_drops_out_of_set_and_records_set():
    mmif, _, tfs = _make_mmif_with_tfs([
        {'points': [0, 1000]},
        {'points': [2000, 3000]},
    ])
    fake_iter = [
        (tfs[0], ['img1'], ['tp1']),
        (tfs[1], ['img2'], ['tp2']),
    ]
    app = labeler_app.Gemma4TimeframeLabeler()
    with patch.object(labeler_app.vdh, 'iter_timeframe_images',
                      return_value=iter(fake_iter)), \
            patch.object(app, 'load_model'), \
            patch.object(app, 'generate_batched',
                         return_value=['Lower Third.', 'Unknown Label']):
        out = app._annotate(
            mmif, **_base_params(labelSet=['Slate', 'Lower Third']))

    out_view = out.views[-1]
    contain = out_view.metadata.contains[AnnotationTypes.TimeFrame]
    assert contain['labelset'] == ['slate', 'lower-third']

    out_tfs = list(out_view.get_annotations(AnnotationTypes.TimeFrame))
    assert len(out_tfs) == 1
    assert out_tfs[0].get_property('label') == 'lower-third'
    assert out_tfs[0].get_property('origins') == [tfs[0].id]


def test_reasoning_block_stripped_and_overrun_skipped():
    mmif, _, tfs = _make_mmif_with_tfs([
        {'points': [0, 1000]},
        {'points': [2000, 3000]},
    ])
    fake_iter = [
        (tfs[0], ['img1'], ['tp1']),
        (tfs[1], ['img2'], ['tp2']),
    ]
    responses = [
        '<|channel>thought\nlooks like a slate\n<channel|>Slate.',
        '<|channel>thought\nstill thinking without closing',
    ]
    app = labeler_app.Gemma4TimeframeLabeler()
    with patch.object(labeler_app.vdh, 'iter_timeframe_images',
                      return_value=iter(fake_iter)), \
            patch.object(app, 'load_model'), \
            patch.object(app, 'generate_batched', return_value=responses):
        out = app._annotate(mmif, **_base_params(useReasoning=True))

    out_tfs = list(out.views[-1].get_annotations(AnnotationTypes.TimeFrame))
    assert len(out_tfs) == 1
    assert out_tfs[0].get_property('label') == 'slate'


def test_max_images_cap_discards_overflow_and_warns(caplog):
    mmif, _, tfs = _make_mmif_with_tfs([{'points': [0, 1000]}])
    images = [f'img{i}' for i in range(35)]
    tp_ids = [f'tp{i}' for i in range(35)]
    app = labeler_app.Gemma4TimeframeLabeler()
    with caplog.at_level(logging.WARNING), \
            patch.object(labeler_app.vdh, 'iter_timeframe_images',
                         return_value=iter([(tfs[0], images, tp_ids)])), \
            patch.object(app, 'load_model'), \
            patch.object(app, 'generate_batched',
                         return_value=['slate']) as gen:
        app._annotate(mmif, **_base_params(maxImagesPerPrompt=30))

    sent = gen.call_args.kwargs['images']
    assert len(sent) == 1
    assert sent[0] == images[:30]
    assert 'discarding the rest' in caplog.text


def test_max_images_zero_disables_cap():
    mmif, _, tfs = _make_mmif_with_tfs([{'points': [0, 1000]}])
    images = [f'img{i}' for i in range(35)]
    tp_ids = [f'tp{i}' for i in range(35)]
    app = labeler_app.Gemma4TimeframeLabeler()
    with patch.object(labeler_app.vdh, 'iter_timeframe_images',
                      return_value=iter([(tfs[0], images, tp_ids)])), \
            patch.object(app, 'load_model'), \
            patch.object(app, 'generate_batched',
                         return_value=['slate']) as gen:
        app._annotate(mmif, **_base_params(maxImagesPerPrompt=0))

    assert len(gen.call_args.kwargs['images'][0]) == 35


def test_missing_video_raises_value_error():
    mmif, _, _ = _make_mmif_with_tfs([{'points': [0, 1000]}],
                                     include_video=False)
    app = labeler_app.Gemma4TimeframeLabeler()
    with pytest.raises(ValueError, match='VideoDocument'):
        app._annotate(mmif, **_base_params())


def test_no_matching_tfs_and_filter_forwarding():
    mmif, _, _ = _make_mmif_with_tfs([])
    app = labeler_app.Gemma4TimeframeLabeler()
    with patch.object(labeler_app.vdh, 'iter_timeframe_images',
                      return_value=iter([])) as it, \
            patch.object(app, 'load_model'):
        out = app._annotate(
            mmif,
            **_base_params(
                tfLabels=['text overlay'],
                tfLabelIgnore=['slate'],
                labelSet=['Lower Third'],
            ))

    assert it.call_args.args[2] == ['text overlay']
    assert it.call_args.args[3] == ['slate']
    contain = out.views[-1].metadata.contains[AnnotationTypes.TimeFrame]
    assert contain['labelset'] == ['lower-third']
