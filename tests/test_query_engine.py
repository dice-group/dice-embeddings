"""Independent fuzzy-logic examples and common KGE/KGFM query contracts."""

import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from dicee import KGE
from dicee.query_answering import QueryAnswerer, QueryContext, QueryScoreAdapter
from dicee.query_answering._query import QUERY_SHAPES, compile_query, index_query
from dicee.query_answering.context import state_fingerprint
from dicee.query_answering.score_adapter import RULE_CALIBRATION, score_features


class TableModel(nn.Module):
    name = 'Table'

    def __init__(self, raw):
        super().__init__()
        self.table = nn.Parameter(torch.as_tensor(raw, dtype=torch.float64).clone())
        self.num_entities, self.num_relations = self.table.shape[:2]
        self.calls = []

    def forward_k_vs_all(self, pairs):
        self.calls.append(pairs.detach().cpu().tolist())
        return self.table[pairs[:, 0], pairs[:, 1]]


def programs(m, beam, tnorm='prod'):
    """Literal formulas, independent of the parser and recursive evaluator."""
    n = len(m)
    a, b, c = (0, (0,)), (1, (1,)), (2, (0,))
    pa, pb, pc = m[0, 0], m[1, 1], m[2, 0]
    conjunction = np.multiply if tnorm == 'prod' else np.minimum
    union = (lambda x, y: x + y - x*y) if tnorm == 'prod' else np.maximum

    def project(prefix, r):
        heads = sorted(range(n), key=lambda h: (-prefix[h], h))[:beam]
        return np.array([max(conjunction(prefix[h], m[h, r, t]) for h in heads) for t in range(n)])

    two = project(pa, 1)
    intersection, disjunction = (a, b), (a, b, (-1,))
    return {
        '1p': (a, pa), '2p': ((0, (0, 1)), two), '3p': ((0, (0, 1, 0)), project(two, 0)),
        '2i': (intersection, conjunction(pa, pb)), '3i': ((a, b, c), conjunction(conjunction(pa, pb), pc)),
        'pi': (((0, (0, 1)), b), conjunction(two, pb)),
        'ip': ((intersection, (1,)), project(conjunction(pa, pb), 1)),
        '2u': (disjunction, union(pa, pb)), 'up': ((disjunction, (1,)), project(union(pa, pb), 1)),
        '2in': ((a, (1, (1, -2))), conjunction(pa, 1-pb)),
        '3in': ((a, c, (1, (1, -2))), conjunction(conjunction(pa, pc), 1-pb)),
        'inp': (((a, (1, (1, -2))), (1,)), project(conjunction(pa, 1-pb), 1)),
        'pin': (((0, (0, 1)), (1, (1, -2))), conjunction(two, 1-pb)),
        'pni': (((0, (0, 1, -2)), b), conjunction(1-two, pb)),
        '4p': ((0, (0, 1, 0, 1)), project(project(two, 0), 1)),
        '4i': ((a, b, c, (3, (1,))), conjunction(conjunction(conjunction(pa, pb), pc), m[3, 1])),
    }


@pytest.fixture
def raw():
    return np.random.default_rng(17).normal(size=(4, 2, 4))


@pytest.mark.parametrize('shape', QUERY_SHAPES)
@pytest.mark.parametrize('beam', [1, 2, 4])
@pytest.mark.parametrize('tnorm', ['prod', 'min'])
def test_all_shapes_against_literal_formulas(raw, shape, beam, tnorm):
    query, expected = programs(1/(1+np.exp(-raw)), beam, tnorm)[shape]
    model = TableModel(raw)
    result = QueryAnswerer(model).predict(query, beam_size=beam, tnorm=tnorm)
    np.testing.assert_allclose(result.numpy(), expected, atol=2e-15, rtol=2e-14)
    assert model.training  # prediction restores its caller's mode
    assert model.table.grad is None


def named(query):
    if isinstance(query, tuple):
        return tuple(named(x) for x in query)
    return 'not' if query == -2 else 'union' if query == -1 else str(query)


def wrapper(model):
    kge = object.__new__(KGE)
    kge.model = model
    # Insertion order deliberately differs from ID order.
    kge.entity_to_idx = {str(i): i for i in reversed(range(model.num_entities))}
    kge.relation_to_idx = {str(i): i for i in range(model.num_relations)}
    return kge


@pytest.mark.parametrize('shape', QUERY_SHAPES)
def test_named_api_limits_batches_and_numeric_ids(raw, shape):
    query, expected = programs(1/(1+np.exp(-raw)), 2)[shape]
    kge = wrapper(TableModel(raw))
    kwargs = dict(query_type=shape, beam_size=2, k=1)
    result = kge.answer_multi_hop_query(query=named(query), **kwargs)
    assert len(result) == 1 and result[0][0] == str(int(np.argmax(expected)))
    scores = kge.answer_multi_hop_query(query=named(query), only_scores=True, **kwargs)
    np.testing.assert_allclose(scores.numpy(), expected, atol=2e-15, rtol=2e-14)
    batch = kge.answer_multi_hop_query(queries=[named(query)] * 2, **kwargs)
    assert batch == [result, result]
    assert kge.answer_multi_hop_query(query=named(query), query_type=shape, k=0) == []


def test_singleton_ties_invalid_queries_and_logits(raw):
    kge = wrapper(TableModel(np.zeros((1, 1, 1))))
    assert kge.answer_multi_hop_query('2p', ('0', ('0', '0')))[0][0] == '0'
    engine = QueryAnswerer(TableModel(np.zeros_like(raw)))
    scores = engine.predict((0, (0, 1)), beam_size=1)
    assert torch.equal(scores, torch.full_like(scores, .25))
    assert engine.scorer.model.calls[1] == [[0, 1]]
    with pytest.raises(ValueError, match='Anchor'):
        engine.predict((4, (0,)))
    with pytest.raises(ValueError, match='Relation'):
        engine.predict((0, (2,)))
    with pytest.raises(ValueError, match='lambda'):
        engine.predict((0, (0, -2)), neg_norm='yager')
    with pytest.raises(ValueError, match='beam_size'):
        engine.predict((0, (0,)), beam_size=0)
    with pytest.raises(ValueError, match='marker'):
        index_query('2in', (('0', ('0',)), ('1', ('1', 'wrong'))), {'0': 0, '1': 1}, {'0': 0, '1': 1})
    raw_engine = QueryAnswerer(TableModel(raw))
    actual = raw_engine.predict(((0, (0,)), (1, (1,))), use_logits=True)
    np.testing.assert_allclose(actual.numpy(), raw[0, 0] * raw[1, 1])
    with pytest.raises(ValueError, match='Raw logits'):
        QueryAnswerer(TableModel(raw), adapter=QueryScoreAdapter('global')).predict((0, (0,)), use_logits=True)


@pytest.mark.parametrize('shape', ['2u', 'up'])
def test_named_unions_accept_marker_omission(raw, shape):
    query = (('0', ('0',)), ('1', ('1',)))
    marked = (*query, ('union',))
    if shape == 'up':
        query, marked = (query, ('0',)), (marked, ('0',))
    kge = wrapper(TableModel(raw))
    torch.testing.assert_close(kge.answer_multi_hop_query(shape, query, only_scores=True),
                               kge.answer_multi_hop_query(shape, marked, only_scores=True))


@pytest.mark.parametrize('norm,parameter', [('standard', 0.), ('sugeno', .5), ('yager', 2.)])
def test_negation_norms(raw, norm, parameter):
    p = 1 / (1 + np.exp(-raw[0, 0]))
    expected = 1-p if norm == 'standard' else (1-p)/(1+parameter*p) if norm == 'sugeno' else (1-p**parameter)**(1/parameter)
    actual = QueryAnswerer(TableModel(raw)).predict((0, (0, -2)), neg_norm=norm, lambda_=parameter)
    np.testing.assert_allclose(actual.numpy(), expected)


def test_observed_proofs_survive_pruning_and_do_not_shortcut_negation():
    raw = np.full((4, 2, 4), -8.)
    raw[0, 0, 0] = 8
    context = QueryContext([(0, 0, 1), (0, 0, 2), (2, 1, 3)], 4, 2)
    engine = QueryAnswerer(TableModel(raw), context=context, observed_mix=1)
    result = engine.predict((0, (0, 1)), beam_size=1)
    # Stable top-1 visits entity 1; the proof via entity 2 is restored separately.
    assert result[3] == 1 and engine.last_info['pruned']
    negated = engine.predict((0, (0, 1, -2)), beam_size=1)
    assert negated[3] > .99 and engine.last_info['negated_pruning']
    exact = engine.predict((0, (0, 1, -2)), beam_size=4)
    assert exact[3] == 0


def test_negation_from_known_facts_excludes_only_their_answers(raw):
    # Known answers: (1, 1) -> {2, 3}; the chain 0 -0-> 1 -1-> reaches {2, 3} too.
    context = QueryContext([(0, 0, 1), (1, 1, 2), (1, 1, 3)], 4, 2)
    engine = QueryAnswerer(TableModel(raw), context=context, observed_mix=1)
    keep = torch.tensor([1., 1., 0., 0.], dtype=torch.float64)
    pa, pb = engine.predict((0, (0,))), engine.predict((1, (1,)))
    two_in = ((0, (0,)), (1, (1, -2)))
    torch.testing.assert_close(engine.predict(two_in, negation='observed'), pa * keep, rtol=1e-14, atol=0)
    # The default still negates the backbone's memberships, not the facts.
    torch.testing.assert_close(engine.predict(two_in), pa * (1 - pb), rtol=1e-14, atol=0)
    pni = ((0, (0, 1, -2)), (1, (1,)))
    torch.testing.assert_close(engine.predict(pni, negation='observed'), pb * keep, rtol=1e-14, atol=0)
    with pytest.raises(ValueError, match='Negation must be'):
        engine.predict(two_in, negation='facts')
    with pytest.raises(ValueError, match='known facts needs'):
        QueryAnswerer(TableModel(raw)).predict(two_in, negation='observed')


def test_cache_bounded_reused_and_invalidated(raw):
    model = TableModel(raw)
    engine = QueryAnswerer(model, cache_bytes=4*8)
    a = (0, (0,))
    before = engine.predict((a, a))
    assert engine.last_info['raw_rows'] == 1 and engine.last_info['cache_hits'] == 1
    assert engine.last_info['cache_bytes'] <= 32
    with torch.no_grad():
        model.table.add_(1)
    after = engine.predict((a, a))
    assert (after > before).all()
    engine.predict((0, (0, 1)), beam_size=4)
    assert engine.last_info['cache_bytes'] <= 32


@pytest.mark.parametrize('name', ['DistMult', 'ULTRA', 'TRIX', 'Flock'])
def test_saved_experiment_query_reload(name, tmp_path):
    from dicee.models import TRIX, ULTRA, DistMult, Flock
    cls = {'DistMult': DistMult, 'ULTRA': ULTRA, 'TRIX': TRIX, 'Flock': Flock}[name]
    settings = dict(model=name, num_entities=4, num_relations=2, embedding_dim=8,
                    ultra_dim=8, ultra_num_layers=2, trix_dim=8, flock_dim=8,
                    flock_walk_num=2, flock_walk_len=8, flock_refinements=2, flock_seed=17)
    model = cls(settings)
    if name != 'DistMult':
        model.set_graph(torch.tensor([[0, 0, 1], [1, 1, 2], [2, 0, 3]]))
    save_experiment(model, settings, tmp_path)
    restored = KGE(path=str(tmp_path))
    actual = restored.answer_multi_hop_query('3p', ('0', ('0', '1', '0')), k=2, only_scores=True)
    expected = QueryAnswerer(model).predict((0, (0, 1, 0)), beam_size=2)
    torch.testing.assert_close(actual, expected)


def save_experiment(model, settings, path):
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(model, 'save_graph'):
        model.save_graph(path/model.graph_filename)
    torch.save(model.state_dict(), path/'model.pt')
    (path/'configuration.json').write_text(json.dumps(settings))
    (path/'report.json').write_text(json.dumps(dict(num_entities=model.num_entities, num_relations=model.num_relations)))
    for name, count in [('entity', model.num_entities), ('relation', model.num_relations)]:
        (path/f'{name}_to_idx.csv').write_text(f',{name}\n' + ''.join(f'{i},{i}\n' for i in range(count)))


def test_generator_and_context_truth_against_boolean_oracle(raw):
    from dicee.query_generator import QueryGenerator
    facts = [(h, r, t) for h, r, t in np.ndindex(raw.shape) if raw[h, r, t] > 0]
    context = QueryContext(facts, 4, 2)
    generator = QueryGenerator.from_context(context)
    for query, expected in programs((raw > 0).astype(float), 4).values():
        answers = set(np.flatnonzero(expected).tolist())
        assert context.answers(compile_query(query)) == answers
        assert generator.achieve_answer(generator.tuple2list(query), generator.ent_in, generator.ent_out) == answers


def test_mixed_module_modes_and_scoring_failure_are_restored(raw, monkeypatch):
    model = TableModel(raw)
    model.add_module('dropout', nn.Dropout())
    model.train()
    model.dropout.eval()
    engine = QueryAnswerer(model)
    engine.predict((0, (0,)))
    assert model.training and not model.dropout.training

    def fail(_):
        raise RuntimeError('scoring failed')
    monkeypatch.setattr(model, 'forward_k_vs_all', fail)
    with pytest.raises(RuntimeError, match='scoring failed'):
        engine.predict((0, (0,)))
    assert model.training and not model.dropout.training


@pytest.mark.parametrize('mode', ['global', 'context', 'context_scores_v1'])
@pytest.mark.parametrize('gamma', [0., .4, 1.])
def test_adapter_against_independent_numpy_formulas(raw, mode, gamma):
    context = QueryContext([(0, 0, 1), (0, 0, 2), (1, 1, 3)], 4, 2)
    conditions = [(0, 0), (1, 1)]
    z = np.stack([raw[h, r] for h, r in conditions])
    observed = np.zeros_like(z, dtype=bool)
    observed[0, [1, 2]], observed[1, 3] = True, True
    base = np.array([[1, np.log1p(2)/np.log1p(4), np.log1p(2)/np.log1p(8), np.log1p(2)/np.log1p(16)],
                     [1, np.log1p(1)/np.log1p(4), np.log1p(1)/np.log1p(8), np.log1p(1)/np.log1p(16)]])
    features = base[:, :1] if mode == 'global' else base
    if mode == 'context_scores_v1':
        prob = np.exp(z - z.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        top = np.sort(z, axis=1)[:, -2:]
        features = np.column_stack((base, np.tanh(z.mean(1)/4), -(prob*np.log(prob)).sum(1)/np.log(4),
                                    np.tanh((top[:, 1]-top[:, 0])/4),
                                    np.tanh(((z*observed).sum(1)/observed.sum(1)-z.mean(1))/4)))
    weights = np.random.default_rng(33).normal(size=(2, features.shape[1]))
    logits = 2**np.tanh(features @ weights[0])[:, None]*z + 4*np.tanh(features @ weights[1])[:, None]
    expected = 1/(1+np.exp(-logits))
    expected[observed] = gamma + (1-gamma)*expected[observed]
    obs, actual_base = context.features(conditions, device='cpu')
    np.testing.assert_allclose(actual_base.numpy(), base)
    np.testing.assert_allclose(score_features(torch.tensor(z), obs, actual_base, mode).numpy(), features, atol=2e-15)
    actual = QueryScoreAdapter(mode, gamma, weights=weights)(torch.tensor(z), obs, actual_base)
    np.testing.assert_allclose(actual.detach().exp().numpy(), expected, atol=2e-15)


def test_adapter_artifacts_bind_actual_weights(raw, tmp_path):
    model = TableModel(raw)
    adapter = QueryScoreAdapter('global', metadata={'backbone_state_sha256': state_fingerprint(model)})
    path = tmp_path/'adapter.json'
    adapter.save(path)
    loaded = QueryScoreAdapter.load(path, model=model)
    torch.testing.assert_close(adapter.weights, loaded.weights)
    checkpoint = tmp_path/'model.pt'
    torch.save({'model': model.state_dict()}, checkpoint)
    catalog = {'all_sources': dict(weights=[[0.]*4]*2, feature_mode='context', observed_mix=1.,
                                 backbone_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())}
    path.write_text(json.dumps(catalog))
    QueryScoreAdapter.load(path, model=model, key='all_sources', checkpoint=checkpoint)
    with pytest.raises(ValueError, match='original checkpoint'):
        QueryScoreAdapter.load(path, model=model, key='all_sources')
    with torch.no_grad():
        model.table[0, 0, 0] += 1
    with pytest.raises(ValueError, match='modified backbone'):
        QueryAnswerer(model, adapter=loaded).predict((0, (0,)))
    with pytest.raises(ValueError, match='modified backbone'):
        QueryScoreAdapter.load(path, model=model, key='all_sources', checkpoint=checkpoint)


@pytest.mark.parametrize('name', ['ULTRA', 'TRIX', 'Flock'])
def test_actual_kgfms_share_the_api_and_restore_context(name):
    from dicee.models import TRIX, ULTRA, Flock
    cls = {'ULTRA': ULTRA, 'TRIX': TRIX, 'Flock': Flock}[name]
    settings = dict(num_entities=4, num_relations=4, ultra_dim=8, ultra_num_layers=2, trix_dim=8,
                    flock_dim=8, flock_walk_num=2, flock_walk_len=8, flock_refinements=2, flock_seed=77)
    facts = torch.tensor([[0, 2, 1], [1, 0, 2], [2, 2, 3]])
    model = cls(settings).set_graph(facts, inverse_relations={2: 1, 0: 3}).eval()
    context = QueryContext.from_model(model)
    assert context.inverse_relations == ((0, 3), (2, 1))
    assert (1, 1, 0) in context.triples and (2, 3, 1) in context.triples
    engine = QueryAnswerer(model, observed_mix=1, seed=19)
    first = engine.predict((0, (2, 0)), beam_size=2)
    assert first[2] == 1 and first.shape == (4,)
    kge = wrapper(model)
    for shape in QUERY_SHAPES:
        query = programs(np.full((4, 2, 4), .5), 2)[shape][0]
        result = kge.answer_multi_hop_query(shape, named(query), only_scores=True, k=2)
        assert result.shape == (4,) and torch.isfinite(result).all()
    if name == 'Flock':
        from dicee.query_answering.engine import AtomicScorer
        state = torch.random.get_rng_state().clone()
        scorer = AtomicScorer(model, seed=9)
        batched = scorer.rows([(0, 2), (1, 0)])
        serial = torch.cat([scorer.rows([(h, r)]) for h, r in [(1, 0), (0, 2)]])
        torch.testing.assert_close(batched, serial.flip(0), rtol=0, atol=0)
        assert torch.equal(state, torch.random.get_rng_state()) and model.seed == 77
    model.set_graph(torch.tensor([[0, 2, 3]]), inverse_relations={2: 1, 0: 3})
    with pytest.raises(ValueError, match='must match'):
        QueryAnswerer(model, context=context)
    after = engine.predict((0, (2,)), beam_size=2)
    assert after[3] == 1 and engine.scorer.context != context


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_scores_stay_on_device(raw):
    model = TableModel(raw).cuda()
    engine = QueryAnswerer(model)
    result = engine.predict((0, (0, 1)))
    assert result.is_cuda
    expected = QueryAnswerer(TableModel(raw)).predict((0, (0, 1)))
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize('shape', QUERY_SHAPES)
@pytest.mark.parametrize('tnorm', ['prod', 'min'])
def test_persistent_cache_matches_formulas_and_owns_returned_scores(raw, shape, tnorm):
    query, expected = programs(1/(1+np.exp(-raw)), 2, tnorm)[shape]
    model = TableModel(raw).eval()
    engine = QueryAnswerer(model, row_batch_size=2)
    first = engine.predict(query, beam_size=2, tnorm=tnorm, return_log_scores=True)
    np.testing.assert_allclose(first.exp().numpy(), expected, atol=2e-15, rtol=2e-14)
    calls = len(model.calls)
    first.fill_(123.)
    second = engine.predict(query, beam_size=2, tnorm=tnorm)
    np.testing.assert_allclose(second.numpy(), expected, atol=2e-15, rtol=2e-14)
    assert len(model.calls) == calls and engine.last_info['raw_rows'] == 0
    assert engine.last_info['cache_hits'] > 0


def test_persistent_lru_eviction_resize_and_disable(raw):
    model = TableModel(raw).eval()
    engine = QueryAnswerer(model, cache_bytes=64)
    for head in (0, 1, 0, 2, 0):
        engine.predict((head, (0,)))
    assert len(model.calls) == 3
    engine.predict((1, (0,)))
    assert engine.last_info['raw_rows'] == 1
    engine.cache_bytes = 32
    engine.predict((1, (0,)))
    assert engine.last_info['raw_rows'] == 0 and engine.last_info['cache_bytes'] == 32
    engine.cache_bytes = 0
    engine.predict((1, (0,)))
    assert engine.last_info['raw_rows'] == 1 and engine.last_info['cache_bytes'] == 0
    # Eviction during a beam batch must not invalidate its in-flight rows.
    engine.cache_bytes = 32
    actual = engine.predict((0, (0, 1)), beam_size=4)
    torch.testing.assert_close(actual, QueryAnswerer(TableModel(raw), cache_bytes=0).predict((0, (0, 1)), beam_size=4))
    engine.clear_cache()
    assert not engine._cache and engine._cache_used == 0


@pytest.mark.parametrize('change', ['inplace', 'parameter', 'buffer', 'load', 'dtype', 'adapter', 'observed', 'context', 'precision'])
def test_persistent_cache_invalidates_changed_inputs(raw, change, monkeypatch):
    model = TableModel(raw).eval()
    model.register_buffer('extra', torch.tensor(0.))
    context = QueryContext([(0, 0, 1)], 4, 2)
    adapter = QueryScoreAdapter('context', observed_mix=.5)
    engine = QueryAnswerer(model, adapter=adapter, context=context)
    query = (0, (0,))
    engine.predict(query)
    engine.predict(query)
    assert engine.last_info['raw_rows'] == 0
    with torch.no_grad():
        if change == 'inplace':
            model.table.add_(1)
        elif change == 'parameter':
            model.table = nn.Parameter(model.table.clone() + 1)
        elif change == 'buffer':
            model.extra.add_(1)
        elif change == 'load':
            model.load_state_dict(dict(table=model.table + 1, extra=model.extra))
        elif change == 'dtype':
            model.float()
        elif change == 'adapter':
            adapter.weights.add_(.1)
        elif change == 'observed':
            adapter.observed_mix = 1.
        elif change == 'context':
            engine.scorer.explicit_context = QueryContext([(0, 0, 2)], 4, 2)
        elif change == 'precision':
            monkeypatch.setattr('dicee.models._inference.float32_precision_token', lambda: ('changed',))
    actual = engine.predict(query)
    assert engine.last_info['raw_rows'] == 1
    expected = QueryAnswerer(model, adapter=adapter, context=engine.scorer.context, cache_bytes=0).predict(query)
    torch.testing.assert_close(actual, expected)


def test_cached_adapter_verification_still_rejects_mutations(raw, monkeypatch):
    import dicee.query_answering.score_adapter as module
    model = TableModel(raw).eval()
    digest = state_fingerprint(model)
    adapter = QueryScoreAdapter('global', metadata={'backbone_state_sha256': digest})
    real_hash, calls = module.state_fingerprint, []
    def counted(value):
        calls.append(value)
        return real_hash(value)
    monkeypatch.setattr(module, 'state_fingerprint', counted)
    engine = QueryAnswerer(model, adapter=adapter)
    engine.predict((0, (0,)))
    engine.predict((0, (0,)))
    assert len(calls) == 1
    with torch.no_grad():
        model.table.add_(1)
    with pytest.raises(ValueError, match='modified backbone'):
        engine.predict((0, (0,)))
    assert len(calls) == 2


def test_inference_tensors_and_training_callers_do_not_persist_rows(raw):
    for inference in (False, True):
        with torch.inference_mode(inference):
            model = TableModel(raw)
        if inference:
            model.eval()
        engine = QueryAnswerer(model)
        engine.predict((0, (0,)))
        engine.predict((0, (0,)))
        assert engine.last_info['raw_rows'] == 1


def test_graph_context_validation_uses_identity_and_detects_changes(monkeypatch):
    from dicee.models import ULTRA
    model = ULTRA(dict(num_entities=3, num_relations=2, ultra_dim=8, ultra_num_layers=2))
    model.set_graph([(0, 0, 1)], inverse_relations={0: 1}).eval()
    context = QueryContext.from_model(model)
    def no_deep_comparison(*args):
        raise AssertionError('must not walk the triples for equality')
    monkeypatch.setattr(QueryContext, '__eq__', no_deep_comparison)
    engine = QueryAnswerer(model, context=context)
    engine.predict((0, (0,)))
    engine.predict((0, (0,)))
    assert engine.last_info['raw_rows'] == 0
    model.set_graph([(0, 0, 2)], inverse_relations={0: 1})
    with pytest.raises(ValueError, match='must match'):
        engine.predict((0, (0,)))


def test_flock_persistent_cache_tracks_sampling():
    from dicee.models import Flock
    model = Flock(dict(num_entities=4, num_relations=2, flock_dim=8, flock_walk_num=2,
                       flock_walk_len=8, flock_refinements=2)).set_graph([(0, 0, 1), (1, 1, 2)]).eval()
    engine = QueryAnswerer(model, seed=13)
    query = (0, (0,))
    engine.predict(query)
    engine.predict(query)
    assert engine.last_info['raw_rows'] == 0
    for attr, value in [('seed', 14), ('samples', 2)]:
        setattr(engine.scorer, attr, value)
        actual = engine.predict(query)
        assert engine.last_info['raw_rows'] == 1
        expected = QueryAnswerer(model, seed=engine.scorer.seed, samples=engine.scorer.samples, cache_bytes=0).predict(query)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_adapter_device_copy_refresh_and_training_gradients(raw):
    adapter = QueryScoreAdapter('global')
    logits = torch.tensor(raw[0, 0][None], device='cuda', dtype=torch.float64)
    with torch.no_grad():
        before = adapter(logits)
        adapter.weights[1, 0].add_(.2)
        after = adapter(logits)
        assert (after > before).all()
        torch.testing.assert_close(after, QueryScoreAdapter('global', weights=adapter.weights).cuda()(logits))
    adapter(logits).sum().backward()
    assert adapter.weights.grad is not None and torch.isfinite(adapter.weights.grad).all()


def test_eval_failure_restores_modes_and_does_not_poison_cache(raw, monkeypatch):
    model = TableModel(raw).eval()
    engine = QueryAnswerer(model)
    original = model.forward_k_vs_all
    def fail(_):
        raise RuntimeError('scoring failed')
    monkeypatch.setattr(model, 'forward_k_vs_all', fail)
    with pytest.raises(RuntimeError, match='scoring failed'):
        engine.predict((0, (0,)))
    assert not model.training and not engine.scorer._evaluating
    monkeypatch.setattr(model, 'forward_k_vs_all', original)
    actual = engine.predict((0, (0,)))
    torch.testing.assert_close(actual, model.table[0, 0].sigmoid())


def test_cache_separates_raw_logits_and_bypasses_autocast(raw):
    model = TableModel(raw).eval()
    engine = QueryAnswerer(model)
    query = (0, (0,))
    engine.predict(query)
    logits = engine.predict(query, use_logits=True)
    torch.testing.assert_close(logits, model.table[0, 0])
    assert engine.last_info['raw_rows'] == 1
    scores = engine.predict(query)
    torch.testing.assert_close(scores, model.table[0, 0].sigmoid())
    assert engine.last_info['raw_rows'] == 1
    with torch.autocast('cpu', dtype=torch.bfloat16):
        for _ in range(2):
            engine.predict(query)
            assert engine.last_info['raw_rows'] == 1


def test_membership_threshold_zeroes_low_memberships_like_ultraquery_lp(tmp_path):
    model = TableModel(np.zeros((4, 1, 4)))
    adapter = QueryScoreAdapter('global', 1., membership_threshold=.5, metadata={'backbone_state_sha256': state_fingerprint(model)})
    raw = torch.tensor([[-2., 0., .1, 3.]], dtype=torch.float64)
    observed, base = QueryContext([(0, 0, 0)], 4, 1).features([(0, 0)], device='cpu')
    scores = adapter(raw, observed, base)
    # Memberships .12, .5, .52, .95: those at or below .5 become zero, unless observed (entity 0 is an observed fact).
    assert scores[0, 0] == 0 and scores[0, 1] == -torch.inf
    torch.testing.assert_close(scores[0, 2:], torch.nn.functional.logsigmoid(raw[0, 2:]), rtol=0, atol=0)
    adapter.save(tmp_path / 'adapter.json')
    loaded = QueryScoreAdapter.load(tmp_path / 'adapter.json', model=model)
    assert loaded.configuration == adapter.configuration and loaded.configuration['membership_threshold'] == .5
    # Adapters without a threshold keep their configuration, so existing artifacts and cache keys do not change.
    assert 'membership_threshold' not in QueryScoreAdapter('global').configuration
    with pytest.raises(ValueError, match='membership_threshold'):
        QueryScoreAdapter('global', membership_threshold=1.)


def test_membership_threshold_runs_in_the_executor_and_keys_its_cache():
    adapter = QueryScoreAdapter('global')
    engine = QueryAnswerer(TableModel(np.random.default_rng(3).normal(size=(5, 2, 5))).eval(), adapter=adapter)
    before = engine.predict(((0, (0,)), (1, (1, -2))))
    adapter.membership_threshold = .6
    after = engine.predict(((0, (0,)), (1, (1, -2))))
    # Zero memberships are ordinary values for the executor, also under negation.
    assert torch.isfinite(after).all() and (after == 0).any() and (after > 0).any() and not torch.equal(before, after)


def test_training_free_calibrations_follow_cqd_hybrid_and_qto(tmp_path):
    model = TableModel(np.zeros((4, 1, 4)))
    raw = torch.tensor([[-2., 0., 1., 3.], [5., 5., 5., 5.]], dtype=torch.float64)
    observed, base = QueryContext([(0, 0, 0), (0, 0, 1)], 4, 1).features([(0, 0), (1, 0)], device='cpu')
    minmax = QueryScoreAdapter('global', 0., fixed_calibration='minmax')(raw, observed, base).exp()
    # CQD-Hybrid: 0.9 (s - min) / (max - min); a constant row has no order and gets zero everywhere.
    torch.testing.assert_close(minmax[0], .9 * (raw[0] + 2) / 5, rtol=0, atol=1e-15)
    assert bool((minmax[1] == 0).all())
    softmax = QueryScoreAdapter('global', 0., fixed_calibration='softmax-degree-tied-cap')(raw, observed, base).exp()
    # QTO: softmax times the observed tail count (two for (0, 0), at least one otherwise), capped at 0.9999.
    expected = (raw.softmax(1) * torch.tensor([[2.], [1.]], dtype=torch.float64)).clamp_max(.9999)
    torch.testing.assert_close(softmax, expected, rtol=1e-12, atol=0)
    facts = QueryScoreAdapter('global', 1., fixed_calibration='softmax-degree-ties',
                              metadata={'backbone_state_sha256': state_fingerprint(model), 'calibration': 'documentation only'})
    scores = facts(raw, observed, base)
    assert scores[0, 0] == 0 and scores[0, 1] == 0 and scores[0, 3] < 0
    facts.save(tmp_path / 'adapter.json')
    loaded = QueryScoreAdapter.load(tmp_path / 'adapter.json', model=model)
    assert loaded.configuration == facts.configuration and loaded.fixed_calibration == 'softmax-degree-ties' and loaded.needs_context
    assert loaded.metadata['calibration'] == 'documentation only'
    # The rule calibration is the default of ``rule``; it binds to the backbone and reloads for it.
    rule = QueryScoreAdapter.rule(model)
    assert (rule.fixed_calibration, rule.observed_mix) == (RULE_CALIBRATION, 1.) == ('softmax-degree-ties', 1.)
    assert torch.equal(rule(raw, observed, base), scores)
    rule.save(tmp_path / 'rule.json')
    assert QueryScoreAdapter.load(tmp_path / 'rule.json', model=model).configuration == rule.configuration
    assert QueryScoreAdapter.rule(model, calibration='softmax-mass-ties', observed_mix=0.).fixed_calibration == 'softmax-mass-ties'
    # The earlier names of the tied controls are refused with their new names.
    for old, new in (('softmax-degree', 'softmax-degree-tied-cap'), ('softmax-mass', 'softmax-mass-tied-cap')):
        with pytest.raises(ValueError, match=new):
            QueryScoreAdapter('global', fixed_calibration=old)
    # The default sigmoid keeps every existing configuration, artifact and cache key unchanged.
    assert 'fixed_calibration' not in QueryScoreAdapter('global').configuration and not QueryScoreAdapter('global').needs_context
    with pytest.raises(ValueError, match='Training-free'):
        QueryScoreAdapter('global', fixed_calibration='minmax', weights=[[1.], [0.]])
    with pytest.raises(ValueError, match='Training-free'):
        QueryScoreAdapter('context_scores', fixed_calibration='softmax-degree-ties')
    with pytest.raises(ValueError, match='fixed calibration'):
        QueryScoreAdapter('global', fixed_calibration='temperature')
    with pytest.raises(ValueError, match='context graph'):
        QueryScoreAdapter('global', fixed_calibration='softmax-degree-ties')(raw)


def test_observed_ties_follow_the_backbone_only_when_asked():
    raw = torch.tensor([[1., 3., 2., 0.]], dtype=torch.float64)
    observed, base = QueryContext([(0, 0, 0), (0, 0, 1), (0, 0, 2)], 4, 1).features([(0, 0)], device='cpu')
    adapter = QueryScoreAdapter('global', 1.)
    plain = adapter(raw, observed, base)
    # Default: every known tail is exactly one, so a beam keeps the lowest entity IDs among them.
    assert bool((plain[0, :3] == 0).all()) and plain[0, 3] < 0
    adapter.observed_tie_break = True
    ordered = adapter(raw, observed, base)
    # Known tails stay within a billionth of one, ordered by the backbone (entity 1 > 2 > 0); other entities are unchanged.
    assert bool((ordered[0, :3] <= 0).all()) and bool((ordered[0, :3] > -1e-9).all())
    assert ordered[0, 1] > ordered[0, 2] > ordered[0, 0]
    assert ordered[0, 3] == plain[0, 3]
    assert 'observed_tie_break' not in adapter.configuration


def test_changing_observed_ties_updates_a_cached_beam():
    raw = np.zeros((4, 2, 4))
    raw[0, 0, 2] = raw[1, 1, 1] = raw[2, 1, 3] = 4.
    context = QueryContext([(0, 0, 1), (0, 0, 2)], 4, 2)
    adapter = QueryScoreAdapter('global', observed_mix=1.)
    engine = QueryAnswerer(TableModel(raw).eval(), context=context, adapter=adapter)
    query = (0, (0, 1))
    # The first hop picks entity 1 by ID or entity 2 by model score.
    assert engine.predict(query, beam_size=1).argmax().item() == 1
    adapter.observed_tie_break = True
    assert engine.predict(query, beam_size=1).argmax().item() == 3


def test_softmax_calibration_variants_and_known_tail_masking():
    raw = torch.tensor([[0., 30., 30.5, 2., 1.], [1., 2., 3., 4., 5.]], dtype=torch.float64)
    observed, base = QueryContext([(0, 0, 0), (0, 0, 3), (0, 0, 4)], 5, 1).features([(0, 0), (1, 0)], device='cpu')
    softmax = QueryScoreAdapter('global', 0., fixed_calibration='softmax')(raw, observed, base).exp()
    # d = 1: the plain softmax, capped below one.
    torch.testing.assert_close(softmax, raw.softmax(1).clamp_max(.9999), rtol=1e-12, atol=0)
    qto = QueryScoreAdapter('global', 0., fixed_calibration='softmax-degree-tied-cap')(raw, observed, base)
    ties = QueryScoreAdapter('global', 0., fixed_calibration='softmax-degree-ties')(raw, observed, base)
    # QTO's memberships up to a millionth; with d = 3, entities 1 and 2 of row 0 both exceed the cap and tie under QTO.
    assert float((qto - ties).abs().max()) <= 1e-6
    assert qto[0, 1] == qto[0, 2] and ties[0, 2] > ties[0, 1]
    assert bool((qto[1] == ties[1]).all())
    masked = QueryScoreAdapter('global', 1., fixed_calibration='softmax-degree-tied-cap', mask_known_logits=True)
    scores = masked(raw, observed, base)
    # Known tails (entities 0, 3 and 4 of row 0) leave the softmax and keep membership one through the override.
    expected = (raw[0, 1:3].softmax(0) * 3).clamp_max(.9999).log()
    torch.testing.assert_close(scores[0, 1:3], expected, rtol=1e-12, atol=0)
    assert scores[0, 0] == 0 and scores[0, 3] == 0 and scores[0, 4] == 0
    assert masked.configuration['mask_known_logits'] is True and 'mask_known_logits' not in QueryScoreAdapter('global').configuration
    with pytest.raises(ValueError, match='Masking known-tail'):
        QueryScoreAdapter('global', fixed_calibration='minmax', mask_known_logits=True)
    # FIT: the softmax times the observed tail count over the softmax mass on the observed tails, so that the observed
    # tails of row 0 (entities 0, 3 and 4) together hold three before the cap; row 1 has none and keeps the softmax.
    fit = QueryScoreAdapter('global', 0., fixed_calibration='softmax-mass-tied-cap')(raw, observed, base).exp()
    share = raw.softmax(1)
    factor = 3 / share[0, [0, 3, 4]].sum()
    torch.testing.assert_close(fit[0], (share[0] * factor).clamp_max(.9999), rtol=1e-12, atol=0)
    torch.testing.assert_close(fit[1], share[1].clamp_max(.9999), rtol=1e-12, atol=0)
    # Before the cap the observed tails hold exactly their count. Here the two unobserved entities hold nearly all of the
    # softmax mass, so the factor is large and lifts them to the cap, above two of the three observed tails.
    torch.testing.assert_close((share[0, [0, 3, 4]] * factor).sum(), torch.tensor(3., dtype=torch.float64), rtol=1e-12, atol=0)
    assert float(factor) > 1e11 and fit[0, 1] == fit[0, 2] == .9999 and fit[0, 0] < fit[0, 4] < .9999
    # With ordered candidates, FIT keeps every membership within a millionth, and the three candidates at the cap
    # (entities 1 and 2, and the observed tail 3) follow their raw scores. Rows and entries below the cap are equal.
    fit_tied = QueryScoreAdapter('global', 0., fixed_calibration='softmax-mass-tied-cap')(raw, observed, base)
    fit_ties = QueryScoreAdapter('global', 0., fixed_calibration='softmax-mass-ties')(raw, observed, base)
    assert float((fit_ties - fit_tied).abs().max()) <= 1e-6 and fit_tied[0, 1] == fit_tied[0, 2] == fit_tied[0, 3]
    assert fit_ties[0, 2] > fit_ties[0, 1] > fit_ties[0, 3] > fit_ties[0, 4]
    assert bool((fit_ties[1] == fit_tied[1]).all()) and bool((fit_ties[0, [0, 4]] == fit_tied[0, [0, 4]]).all())
    for calibration in ('softmax-mass-ties', 'softmax-mass-tied-cap'):
        with pytest.raises(ValueError, match='softmax-mass'):
            QueryScoreAdapter('global', fixed_calibration=calibration, mask_known_logits=True)
