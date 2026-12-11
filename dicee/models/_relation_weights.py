"""Exact incidence-count and entity-pair weights for ULTRA's relation graph (pure PyTorch, CPU).

ULTRA's relation graph links two relations when they share an entity in a role pair: head-head, tail-tail, head-tail
or tail-head (edge types 0 to 3, ``INCIDENCE_PAIRS``). Official ULTRA uses only the binary support of these links.
``relation_count_weights`` gives each link the normalized count ``sqrt(c^2 / (d_a d_b))``, where ``c`` counts the
entities that carry both relations in their roles and ``d_a``, ``d_b`` count the entities of each relation in its role.
The value is formed from the reduced exact fraction, so equal fractions give equal float64 weights.
``pair_channel_weights`` gives the two entity-pair channels (edge types 4 and 5): how many entity pairs carry both
relations in the same orientation, or in the reverse one, divided by ``sqrt(deg_a deg_b)`` of the relations' triple
counts. A self-link ``(x, r, x)`` is its own reverse pair, so these two channels give a relation of self-links and a
relation of reverse pairs the same weights. With ``self_channel`` the self-links leave the two channels and a third
channel (edge type 6, ``SELF_EDGE_TYPE``) counts the entities with a self-link under both relations, with the same
normalization; its diagonal is the share of self-links among a relation's triples.

Every function takes the direct observed triples ``[E, 3]`` (CPU, int64) with relation ids below ``num_relations``.
Technical inverses ``(t, r + R, h)`` are added inside, so relation ids of the results run over ``2R``. No truth,
label or rule enters. Training and inference both build their weights here.

The memory of every function grows with the number of triples and with ``R^2``, never with entities times relations.
"""
import math
from typing import Sequence

import torch

INCIDENCE_PAIRS = ((0, 0), (1, 1), (0, 1), (1, 0))
"""Role pairs (0 = head, 1 = tail) of ULTRA's relation-graph edge types 0 to 3: hh, tt, ht, th."""

PAIR_EDGE_TYPES = (4, 5)
"""Relation-graph edge types of the same-orientation and the reverse-orientation entity-pair channel."""

SELF_EDGE_TYPE = 6
"""Relation-graph edge type of the self-link channel (``ultra_pair_channels='self'``)."""


def unique_rows(rows: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
    """The unique rows of an integer table in lexicographic order, equal to ``rows.unique(dim=0)``.

    One int64 key per row keeps the order of the rows, and a sort of keys is many times faster than a sort of rows.
    Rows without an exact key (another dtype than int64, a value outside its bound, or a product of the bounds beyond
    int64) take the sort of rows.

    Args:
        rows: An integer table ``[E, C]``.
        sizes: The exclusive upper bound of each column; the values start at 0.

    Returns:
        The unique rows ``[U, C]``. Rows that are unique and in order already come back as they are, without a copy.
    """
    if rows.ndim != 2 or rows.shape[1] != len(sizes):
        raise ValueError('Require a table with one size per column')
    if len(rows) < 2:
        return rows
    if rows.dtype != torch.long or math.prod(sizes) > torch.iinfo(torch.int64).max or rows.min() < 0 \
            or any(rows[:, column].max() >= size for column, size in enumerate(sizes)):
        return rows.unique(dim=0)
    key = rows[:, 0].clone()
    for column, size in enumerate(sizes[1:], 1):
        key.mul_(size).add_(rows[:, column])
    if bool((key[1:] > key[:-1]).all()):
        return rows
    key = torch.unique(key)
    columns = []
    for size in reversed(sizes[1:]):
        columns.append(key % size)
        key = key.div_(size, rounding_mode='floor')
    return torch.stack((key, *reversed(columns)), dim=1)


def _checked(direct: torch.Tensor, num_entities: int, num_relations: int) -> torch.Tensor:
    """The unique direct triples, after the input checks."""
    if min(num_entities, num_relations) < 1 or num_entities * max(num_entities, 2 * num_relations) > torch.iinfo(torch.int64).max:
        raise ValueError('Require positive graph sizes with safe exact int64 products')
    if direct.device.type != 'cpu' or direct.dtype != torch.long or direct.ndim != 2 or direct.shape[1] != 3:
        raise ValueError('Require a CPU int64 tensor of direct triples with shape [E, 3]')
    if direct.numel() and (direct.min() < 0 or direct[:, (0, 2)].max() >= num_entities or direct[:, 1].max() >= num_relations):
        raise ValueError('Direct triples must use entity and relation ids within bounds')
    return unique_rows(direct, (num_entities, num_relations, num_entities))


def incidence_counts(direct: torch.Tensor, num_entities: int, num_relations: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Incidence co-occurrence counts and role degrees of every relation, technical inverses included.

    An entity contributes once to a relation's role, however many neighbours it has under that relation.

    Args:
        direct: Direct observed triples, CPU int64 ``[E, 3]``.
        num_entities: Number of entities.
        num_relations: Number of direct relations ``R``.

    Returns:
        ``counts`` int64 ``[4, 2R, 2R]`` (``counts[k, a, b]``: entities in role ``INCIDENCE_PAIRS[k][0]`` of relation
        ``a`` and role ``INCIDENCE_PAIRS[k][1]`` of relation ``b``) and ``degrees`` int64 ``[2, 2R]`` (entities per role).
    """
    direct = _checked(direct, num_entities, num_relations)
    relations = 2 * num_relations
    # An entity is the head of a relation when it is the tail of the technical inverse. So the heads of all 2R
    # relations give every count: the tail role of relation r is the head role of relation r + R (modulo 2R).
    key = torch.unique(torch.cat((direct[:, 0] * relations + direct[:, 1],
                                  direct[:, 2] * relations + direct[:, 1] + num_relations)))
    # The keys are unique and in order, so the matrix is coalesced. torch.stack gives the index its own memory: the
    # sparse product of torch reads the transposed view of a table as if it were contiguous.
    heads = torch.stack((key // relations, key % relations))
    incidence = torch.sparse_coo_tensor(heads, torch.ones(len(key), dtype=torch.float64), (num_entities, relations),
                                        is_coalesced=True)
    # Float64 sums of unit entries are exact: every count is an integer of at most num_entities < 2^53.
    shared = torch.sparse.mm(incidence.T, incidence).to_dense().long()
    degree = torch.bincount(heads[1], minlength=relations)
    as_tail = (torch.arange(relations) + num_relations) % relations
    counts = torch.stack((shared, shared[as_tail][:, as_tail], shared[:, as_tail], shared[as_tail]))   # hh, tt, ht, th
    return counts, torch.stack((degree, degree[as_tail]))


def relation_count_weights(direct: torch.Tensor, num_entities: int, num_relations: int) -> torch.Tensor:
    """Normalized incidence counts ``sqrt(c^2 / (d_a d_b))`` of all relation pairs, from the reduced exact fraction.

    Args:
        direct: Direct observed triples, CPU int64 ``[E, 3]``.
        num_entities: Number of entities.
        num_relations: Number of direct relations ``R``.

    Returns:
        Float64 ``[4, 2R, 2R]``, indexed by edge type, then the two relations of an edge.
    """
    counts, degrees = incidence_counts(direct, num_entities, num_relations)
    denominator = torch.stack([degrees[a, :, None] * degrees[b, None, :] for a, b in INCIDENCE_PAIRS]).clamp_min(1)
    numerator = counts.square()
    common = torch.gcd(numerator, denominator)
    reduced_numerator: torch.Tensor = numerator // common
    reduced_denominator: torch.Tensor = denominator // common
    return (reduced_numerator.double() / reduced_denominator.double()).sqrt()


def pair_counts(direct: torch.Tensor, num_entities: int, num_relations: int, self_links: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Entity-pair co-occurrence counts of all relation pairs, in O(E + R^2) space instead of O(N^2).

    The trivial matches of a relation with itself (same orientation) and with its own technical inverse (reverse
    orientation) are removed.

    Args:
        direct: Direct observed triples, CPU int64 ``[E, 3]``.
        num_entities: Number of entities.
        num_relations: Number of direct relations ``R``.
        self_links: Count the pairs ``(x, x)`` of self-links as well (the default). ``False`` leaves them out of the
            counts; the degrees always count every triple.

    Returns:
        ``counts`` int64 ``[2, 2R, 2R]`` (0: pairs ``(h, t)`` under both relations; 1: ``(h, t)`` under the first and
        ``(t, h)`` under the second) and ``degree`` int64 ``[2R]`` (triples per relation).
    """
    direct = _checked(direct, num_entities, num_relations)
    relations = 2 * num_relations
    degree = torch.bincount(direct[:, 1], minlength=num_relations).repeat(2)
    loop = direct[:, 0] == direct[:, 2]
    if not self_links:
        direct, loop = direct[~loop], loop[~loop]
    # An entity pair with one fact matches only that fact (same orientation) and its technical inverse (reverse
    # orientation). Both matches are removed below, so only the pairs with more facts enter the products. A self-link
    # and its technical inverse are two facts of one pair.
    pair = torch.minimum(direct[:, 0], direct[:, 2]) * num_entities + torch.maximum(direct[:, 0], direct[:, 2])
    _, ids, facts = torch.unique(pair, return_inverse=True, return_counts=True)
    direct = direct[(facts[ids] > 1) | loop]
    inverse = direct[:, [2, 1, 0]]
    inverse[:, 1] += num_relations
    triples = torch.cat((direct, inverse))
    if not len(triples):
        return torch.zeros((2, relations, relations), dtype=torch.long), degree
    # Float64 sparse sums of unit entries are exact below 2^53.
    if len(triples) >= 2 ** 53:
        raise ValueError('Pair counts exceed exact float64 integer arithmetic')
    keys, ids = torch.unique(triples[:, 0] * num_entities + triples[:, 2], sorted=True, return_inverse=True)
    reverse_ids = torch.searchsorted(keys, triples[:, 2] * num_entities + triples[:, 0])
    matrices = [torch.sparse_coo_tensor(torch.stack((row, triples[:, 1])), torch.ones(len(triples), dtype=torch.float64),
                                        (len(keys), relations)).coalesce() for row in (ids, reverse_ids)]
    counts = torch.stack([torch.sparse.mm(matrices[0].T, right).to_dense().long() for right in matrices])
    relation = torch.arange(relations)
    counts[0, relation, relation] = 0
    counts[1, relation, (relation + num_relations) % relations] = 0
    return counts, degree


def self_link_counts(direct: torch.Tensor, num_entities: int, num_relations: int) -> torch.Tensor:
    """How many entities have a self-link under both relations of a pair, technical inverses included.

    Args:
        direct: Direct observed triples, CPU int64 ``[E, 3]``.
        num_entities: Number of entities.
        num_relations: Number of direct relations ``R``.

    Returns:
        Int64 ``[2R, 2R]``. The diagonal holds the self-links of each relation; a relation and its technical inverse have
        the same self-links.
    """
    direct = _checked(direct, num_entities, num_relations)
    relations = 2 * num_relations
    loops = direct[direct[:, 0] == direct[:, 2], :2]
    if not len(loops):
        return torch.zeros((relations, relations), dtype=torch.long)
    loops = torch.cat((loops, loops + torch.tensor((0, num_relations))))   # a self-link is its own technical inverse
    # Float64 sparse sums of unit entries are exact below 2^53 (the triples are unique, so every entry is 1).
    incidence = torch.sparse_coo_tensor(loops.T, torch.ones(len(loops), dtype=torch.float64), (num_entities, relations)).coalesce()
    counts: torch.Tensor = torch.sparse.mm(incidence.T, incidence).to_dense().long()
    return counts


def pair_channel_weights(direct: torch.Tensor, num_entities: int, num_relations: int, self_channel: bool = False) -> torch.Tensor:
    """Entity-pair channel weights ``count / sqrt(deg_a deg_b)`` of all relation pairs.

    Args:
        direct: Direct observed triples, CPU int64 ``[E, 3]``.
        num_entities: Number of entities.
        num_relations: Number of direct relations ``R``.
        self_channel: Leave the self-links out of the two pair channels and append the self-link channel
            (``self_link_counts`` with the same normalization). On a graph without self-links the two pair channels
            do not change and the third channel is zero.

    Returns:
        Float64 ``[2, 2R, 2R]``: channel (same, reverse orientation), then the two relations of an edge. With
        ``self_channel`` ``[3, 2R, 2R]``, the self-link channel last.
    """
    counts, degree = pair_counts(direct, num_entities, num_relations, self_links=not self_channel)
    denominator = (degree[:, None] * degree[None, :]).clamp_min(1).double().sqrt()
    weights: torch.Tensor = counts.double() / denominator
    if self_channel:
        weights = torch.cat((weights, (self_link_counts(direct, num_entities, num_relations).double() / denominator)[None]))
    return weights
