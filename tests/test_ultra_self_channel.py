"""ULTRA's self-link channel: ``ultra_pair_channels='self'`` and the analysis variant ``PCSUltra-S``.

A self-link ``(x, r, x)`` is its own reverse pair, so the two pair channels give a relation of self-links and a relation
of reverse pairs the same weights. With ``'self'`` the self-links leave the two channels and enter edge type 6. The
option must leave every other value of the model with ``'on'`` unchanged: the seventh table row is zero and draws no
random number, and a graph without self-links has the same relation graph.
"""
import pytest
import torch

from dicee.models._relation_weights import SELF_EDGE_TYPE, pair_channel_weights, pair_counts, relation_count_weights, self_link_counts
from dicee.models.ultra import PAIR_CHANNELS, ULTRA
from dicee.synthetic_kg.checkpoint import CheckpointError, make_checkpoint, model_from_checkpoint
from dicee.synthetic_kg.determinism import THREADS, torch_threads
from dicee.synthetic_kg.prepare import prepare_world
from dicee.synthetic_kg.variants import ANALYSIS_VARIANTS, VARIANTS, initial_model, variant_of
from tests.proofpfn_fixtures import pinned_world

# 5 entities and 3 relations; (3, 2, 3) is a self-link.
FACTS = torch.tensor([[0, 0, 1], [0, 0, 2], [1, 1, 2], [2, 0, 3], [3, 1, 0], [3, 2, 3], [1, 2, 0]])
NO_LOOPS = FACTS[FACTS[:, 0] != FACTS[:, 2]]
REFLEXIVE = torch.tensor([[x, 0, x] for x in range(6)])
SYMMETRIC = torch.tensor([[0, 0, 1], [1, 0, 0], [2, 0, 3], [3, 0, 2], [4, 0, 5], [5, 0, 4]])
NORMALIZED = dict(ultra_relation_weighting='normalized')


@pytest.fixture(autouse=True)
def two_threads():
    with torch_threads(THREADS):
        yield


def small(**options) -> ULTRA:
    return ULTRA(dict(num_entities=5, num_relations=3, ultra_dim=8, ultra_num_layers=2, **options))


def tables(model: ULTRA) -> list[str]:
    return [k for k in model.state_dict() if k.startswith('relation_model.layers.') and k.endswith('.relation.weight')]


def test_only_the_self_channel_separates_self_links_from_reverse_pairs():
    assert torch.equal(relation_count_weights(REFLEXIVE, 6, 1), relation_count_weights(SYMMETRIC, 6, 1))
    assert torch.equal(pair_channel_weights(REFLEXIVE, 6, 1), pair_channel_weights(SYMMETRIC, 6, 1))
    reflexive = pair_channel_weights(REFLEXIVE, 6, 1, self_channel=True)
    symmetric = pair_channel_weights(SYMMETRIC, 6, 1, self_channel=True)
    assert reflexive.shape == symmetric.shape == (3, 2, 2) and reflexive.dtype == torch.float64
    assert not reflexive[:2].any() and torch.equal(reflexive[2], torch.ones(2, 2, dtype=torch.float64))
    assert torch.equal(symmetric[:2], pair_channel_weights(SYMMETRIC, 6, 1)) and not symmetric[2].any()
    # half self-links, half reverse pairs: each channel holds its half
    mixed = pair_channel_weights(torch.cat((REFLEXIVE[:2], SYMMETRIC[2:4])), 6, 1, self_channel=True)
    assert torch.equal(mixed[2], torch.full((2, 2), 0.5, dtype=torch.float64)) and mixed[0, 0, 1] == 0.5 and mixed[1, 0, 0] == 0.5


def test_self_link_counts_by_hand():
    counts = self_link_counts(FACTS, 5, 3)
    # Relations 0, 1, 2 and their technical inverses 3, 4, 5. Entity 3 has a self-link under relation 2 and its inverse.
    assert counts.shape == (6, 6) and counts.dtype == torch.long
    assert {(a, b) for a, b in counts.nonzero().tolist()} == {(2, 2), (2, 5), (5, 2), (5, 5)} and int(counts.sum()) == 4
    weights = pair_channel_weights(FACTS, 5, 3, self_channel=True)
    assert weights[2, 2, 2] == 0.5   # one self-link among the two triples of relation 2
    both = torch.tensor([[0, 0, 0], [1, 0, 1], [0, 1, 0], [2, 1, 3]])   # entity 0 has a self-link under both relations
    counts = self_link_counts(both, 4, 2)
    assert counts[0, 0] == 2 and counts[1, 1] == 1 and counts[0, 1] == counts[1, 0] == 1 and counts[0, 3] == 1 and counts[2, 2] == 2
    assert not self_link_counts(NO_LOOPS, 5, 3).any()


def test_a_graph_without_self_links_keeps_its_pair_channels():
    separated = pair_channel_weights(NO_LOOPS, 5, 3, self_channel=True)
    assert torch.equal(separated[:2], pair_channel_weights(NO_LOOPS, 5, 3)) and not separated[2].any()
    counts, degree = pair_counts(FACTS, 5, 3, self_links=False)
    assert torch.equal(degree, pair_counts(FACTS, 5, 3)[1])              # the degrees count every triple
    assert torch.equal(counts, pair_counts(NO_LOOPS, 5, 3)[0])           # the counts are those of the graph without self-links
    assert int(pair_counts(FACTS, 5, 3)[0].sum()) > int(counts.sum())    # the default counts the self-link as a pair


def test_option_and_the_seventh_table_row():
    assert PAIR_CHANNELS == ('off', 'on', 'self') and SELF_EDGE_TYPE == 6
    with pytest.raises(ValueError, match="ultra_pair_channels='self' requires"):
        small(ultra_pair_channels='self')
    torch.manual_seed(7)
    on = small(**NORMALIZED, ultra_pair_channels='on')
    after_on = torch.get_rng_state()
    torch.manual_seed(7)
    own = small(**NORMALIZED, ultra_pair_channels='self')
    assert torch.equal(torch.get_rng_state(), after_on)   # the seventh row draws no random number
    a, b = on.state_dict(), own.state_dict()
    assert list(a) == list(b) and len(tables(own)) == 2
    for key in a:
        if key in tables(own):
            assert b[key].shape == (7, 8) and torch.equal(b[key][:6], a[key]) and not b[key][6].any()
        else:
            assert torch.equal(a[key], b[key])
    assert all(p.requires_grad for p in own.parameters())


def test_relation_graph_layout():
    on = small(**NORMALIZED, ultra_pair_channels='on').set_graph(FACTS)
    own = small(**NORMALIZED, ultra_pair_channels='self').set_graph(FACTS)
    block = int((on.rel_edge_type < 4).sum())
    assert torch.equal(own.rel_edge_index[:, :block], on.rel_edge_index[:, :block])
    assert torch.equal(own.rel_edge_type[:block], on.rel_edge_type[:block]) and torch.equal(own.rel_edge_weight[:block], on.rel_edge_weight[:block])
    direct = own.graph_triples[own.graph_triples[:, 1] < own.num_direct_relations]
    weights = pair_channel_weights(direct, 5, 3, self_channel=True)
    kind, rows, cols = weights.nonzero(as_tuple=True)
    assert torch.equal(own.rel_edge_type[block:], kind + 4) and torch.equal(own.rel_edge_index[:, block:], torch.stack((rows, cols)))
    assert torch.equal(own.rel_edge_weight[block:], weights[kind, rows, cols].float())
    assert int((own.rel_edge_type == SELF_EDGE_TYPE).sum()) == 4 and int(on.rel_edge_type.max()) == 5
    # without a self-link the two options give the same relation graph
    on, own = (small(**NORMALIZED, ultra_pair_channels=value).set_graph(NO_LOOPS) for value in ('on', 'self'))
    assert torch.equal(own.rel_edge_index, on.rel_edge_index) and torch.equal(own.rel_edge_type, on.rel_edge_type)
    assert torch.equal(own.rel_edge_weight, on.rel_edge_weight)
    with pytest.raises(ValueError, match="built for ultra_relation_weighting='normalized', ultra_pair_channels='on'"):
        graph, mapping, num_direct = on.graph_triples, on.relation_id_map, on.num_direct_relations
        from dicee.models.ultra import relation_graph
        small(**NORMALIZED, ultra_pair_channels='self').attach_graph(graph, mapping, 5, 3, num_direct, relation_graph(graph, 5, num_direct, 'normalized', 'on'))


def test_scores_and_the_gradient_of_the_self_row():
    model = small(**NORMALIZED, ultra_pair_channels='self', ultra_query_batch_size=2).set_graph(FACTS)
    queries = FACTS[:, :2]
    scores = model.train()(queries)
    assert scores.shape == (len(FACTS), 5) and torch.isfinite(scores).all()
    scores.sum().backward()
    rows = [layer.relation.weight.grad[SELF_EDGE_TYPE] for layer in model.relation_model.layers]
    assert all(p.grad is not None for p in model.relation_model.parameters()) and any(bool(row.abs().sum() > 0) for row in rows)
    model.eval().requires_grad_(False)
    scores = model(queries)
    assert torch.isfinite(scores).all()
    model.query_batch_size = 1
    model.clear_inference_cache()
    torch.testing.assert_close(model(queries), scores)
    assert model.forward_k_vs_all_heads(FACTS[:, 1:]).shape == (len(FACTS), 5)


def test_the_self_row_matters_only_with_a_self_link():
    def pair_of_models():
        torch.manual_seed(3)
        on = small(**NORMALIZED, ultra_pair_channels='on')
        torch.manual_seed(3)
        own = small(**NORMALIZED, ultra_pair_channels='self')
        with torch.no_grad():
            for layer in own.relation_model.layers:
                layer.relation.weight[SELF_EDGE_TYPE].fill_(0.7)
        return on.eval().requires_grad_(False), own.eval().requires_grad_(False)

    on, own = pair_of_models()
    assert torch.equal(on.set_graph(NO_LOOPS)(NO_LOOPS[:, :2]), own.set_graph(NO_LOOPS)(NO_LOOPS[:, :2]))
    on, own = pair_of_models()
    assert not torch.equal(on.set_graph(FACTS)(FACTS[:, :2]), own.set_graph(FACTS)(FACTS[:, :2]))


def test_the_analysis_variant():
    assert list(ANALYSIS_VARIANTS) == ['PCSUltra-S'] and 'PCSUltra-S' not in VARIANTS and len(VARIANTS) == 11
    preset, base = variant_of('PCSUltra-S'), VARIANTS['PCUltra-S']
    assert preset is ANALYSIS_VARIANTS['PCSUltra-S'] and variant_of(preset) is preset
    assert (preset.prior, preset.target, preset.order_sha256) == (base.prior, base.target, base.order_sha256)
    assert preset.model_config() == dict(base.model_config(), ultra_pair_channels='self')
    with pytest.raises(KeyError, match='PCSUltra-S'):
        variant_of('PCSUltra')


@pytest.mark.parametrize('seed', [42, 43, 44])
def test_the_analysis_variant_starts_from_the_weights_of_pcultra(seed):
    base, own = initial_model('PCUltra-S', seed).state_dict(), initial_model('PCSUltra-S', seed).state_dict()
    assert list(base) == list(own) and len(own) == 82
    for key in base:
        if key.startswith('relation_model.layers.') and key.endswith('.relation.weight'):
            assert own[key].shape == (7, 64) and torch.equal(own[key][:6], base[key]) and not own[key][6].any()
        else:
            assert torch.equal(own[key], base[key])


def test_checkpoint_of_the_analysis_variant():
    order = VARIANTS['PCUltra-S'].pinned_order(42)
    values = dict(seed=42, updates=0, weights='raw', order_sha256=order, provenance={'source': 'test'})
    stored = make_checkpoint(initial_model('PCSUltra-S', 42).state_dict(), variant='PCSUltra-S', **values)
    model = model_from_checkpoint(stored)
    assert (model.relation_weighting, model.pair_channels) == ('normalized', 'self') and stored['model_config']['ultra_pair_channels'] == 'self'
    with pytest.raises(CheckpointError, match='keys and shapes of PCSUltra-S'):
        make_checkpoint(initial_model('PCUltra-S', 42).state_dict(), variant='PCSUltra-S', **values)


def test_prepared_structured_world_has_self_link_edges():
    """A structured world holds self-links; the plain world of the pins holds none."""
    slot, generated = pinned_world('42/synthetic/structured/1')
    on, own = (prepare_world(generated, slot, 'normalized', value) for value in ('on', 'self'))
    for task in on.tasks:
        a, b = on.tasks[task].graph.relation_graph, own.tasks[task].graph.relation_graph
        block = int((a.edge_type < 4).sum())
        assert b.pair_channels == 'self' and torch.equal(a.edge_index[:, :block], b.edge_index[:, :block])
        assert torch.equal(a.edge_weight[:block], b.edge_weight[:block])
        assert int((b.edge_type == SELF_EDGE_TYPE).sum()) > 0 and int(a.edge_type.max()) == 5
        model = initial_model('PCSUltra-S', 42)
        own.tasks[task].graph.attach(model)
        assert int((model.rel_edge_type == SELF_EDGE_TYPE).sum()) == int((b.edge_type == SELF_EDGE_TYPE).sum())
    slot, generated = pinned_world('42/synthetic/plain/0')
    on, own = (prepare_world(generated, slot, 'normalized', value) for value in ('on', 'self'))
    for task in on.tasks:
        a, b = on.tasks[task].graph.relation_graph, own.tasks[task].graph.relation_graph
        assert torch.equal(a.edge_index, b.edge_index) and torch.equal(a.edge_type, b.edge_type) and torch.equal(a.edge_weight, b.edge_weight)
