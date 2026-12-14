"""Shared graph-conditioned model support, extracted from the DICE ULTRA implementation.

Architecture and graph construction adapted from
https://github.com/DeepGraphLearning/ULTRA at commit
427966ad8ed60420eef034063d44f3153addff90. Reference fixtures and the grouped
sampling and adversarial loss implementations also follow this upstream work.
Graphs are runtime context, excluded from the transferable state dictionary.

MIT License

Copyright (c) 2023 MilaGraph

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from pathlib import Path
from typing import Any, Mapping, Optional, Self, Union

import torch
from torch import nn

from ._fused_message import tensor_version
from ._inference import float32_precision_token, to_device
from ._relation_weights import unique_rows
from .base_model import BaseKGE


class GraphKGE(BaseKGE):
    """Shared graph lifecycle and entity-scoring interfaces for graph foundation models."""

    name = 'GraphKGE'
    config_prefix = 'graph'
    graph_filename = 'graph.pt'
    checkpoint_hint = 'all keys and shapes must match'
    deterministic_inference = False

    def __init__(self, args):
        args = dict(args)
        if args.get('byte_pair_encoding'):
            raise ValueError(f'{self.name} does not support BPE')
        if args.get('normalization') not in (None, 'None'):
            raise ValueError(f'{self.name} uses its own layer normalization; set normalization=None')
        args['normalization'] = None
        super().__init__(args)
        self.query_batch_size = args.get(f'{self.config_prefix}_query_batch_size', 8)
        if self.query_batch_size < 1:
            raise ValueError('Query batch size must be positive')
        for name in ('graph_triples', 'relation_id_map', 'edge_index', 'edge_type'):
            self.register_buffer(name, None, persistent=False)
        self.num_direct_relations = 0
        # Which relation conditions relation reasoning for a tail query (h, r, ?): 'direct', as upstream link
        # prediction does (an inverse query uses its direct relation), or 'query', the queried relation itself.
        self.relation_conditioning = 'direct'

    def clear_inference_cache(self):
        """Drop derived representations when graph, weights or device change."""

    def set_inference_backend(self, backend):
        if backend not in ('auto', 'torch', 'triton'):
            raise ValueError('graph_inference_backend must be auto, torch, or triton')
        self._inference_backend = backend
        for module in self.modules():
            if hasattr(module, 'inference_backend'):
                module.inference_backend = backend
        self.clear_inference_cache()
        return self

    def inference_token(self):
        tensors = list(self.parameters()) + list(self.buffers())
        if any(t.is_inference() for t in tensors):
            return None
        return (getattr(self, '_inference_backend', 'auto'), self.relation_conditioning, torch.is_autocast_enabled(self.device.type),
                torch.are_deterministic_algorithms_enabled(),
                float32_precision_token(),
                tuple(getattr(m, 'inference_compile', False) for m in self.modules() if hasattr(m, 'inference_backend')),
                tuple((id(t), tensor_version(t), t.device, t.dtype) for t in tensors))

    def train(self, mode=True):
        if mode:
            self.clear_inference_cache()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.clear_inference_cache()
        return super()._apply(fn, recurse=recurse)

    def _build_relation_graph(self):
        raise NotImplementedError

    def init_entity_embeddings(self, embedding_dim=None):
        pass

    def init_relation_embeddings(self, embedding_dim=None):
        pass

    def get_embeddings(self):
        raise NotImplementedError(f'{self.name} has query-conditioned representations, not static embedding tables')

    @classmethod
    def internal_graph(cls, triples: Any, num_entities: int, num_relations: int, inverse_relations: Optional[Mapping[int, int]] = None,
                       device: Union[str, torch.device, None] = None) -> tuple[torch.Tensor, torch.Tensor, int]:
        """The internal graph of ``set_graph``, computed without a model (for example in a worker process).

        Direct relations keep their order and get the internal ids ``0 .. num_direct - 1``; the inverse of internal
        relation ``r`` is ``r + num_direct``. Repeated facts and supplied inverse facts are deduplicated.

        Args:
            triples: External ``(h, r, t)`` facts ``[N, 3]``.
            num_entities: Number of entities.
            num_relations: Number of external relations.
            inverse_relations: Maps direct external relation ids to the ids of their inverses; ``None``: every relation
                is direct.
            device: The device of the result (default: that of ``triples``).

        Returns:
            ``(graph_triples, relation_id_map, num_direct)``: the sorted unique internal facts with technical inverses
            ``[E, 3]``, the internal id of every external relation ``[num_relations]``, and the number of direct relations.
        """
        triples = torch.as_tensor(triples, dtype=torch.long, device=device)   # read only: the copy follows below
        if triples.ndim != 2 or triples.shape[1] != 3 or not len(triples):
            raise ValueError(f'{cls.name} requires a nonempty [N, 3] training graph')
        if num_entities < 1 or num_relations < 1:
            raise ValueError('Positive vocabulary sizes are required')
        if triples.min() < 0 or triples[:, [0, 2]].max() >= num_entities or triples[:, 1].max() >= num_relations:
            raise ValueError('Graph IDs are outside the supplied vocabulary')
        pairs = {int(k): int(v) for k, v in (inverse_relations or {}).items()}
        if (len(set(pairs.values())) != len(pairs) or set(pairs) & set(pairs.values())
                or any(min(k, v) < 0 or max(k, v) >= num_relations for k, v in pairs.items())):
            raise ValueError('Inverse relation mapping must contain disjoint, valid direct/inverse pairs')
        direct = sorted(set(range(num_relations)) - set(pairs.values()))
        num_direct = len(direct)
        mapping = torch.empty(num_relations, dtype=torch.long, device=triples.device)
        for internal, external in enumerate(direct):
            mapping[external] = internal
            if external in pairs:
                mapping[pairs[external]] = internal + num_direct
        converted = triples.clone()
        converted[:, 1] = mapping[converted[:, 1]]
        inverse = converted[:, [2, 1, 0]]   # an index list gives a copy
        inverse[:, 1] = (inverse[:, 1] + num_direct) % (2 * num_direct)
        return unique_rows(torch.cat((converted, inverse)), (num_entities, 2 * num_direct, num_entities)), mapping, num_direct

    def set_graph(self, triples, num_entities=None, num_relations=None, inverse_relations=None):
        """Attach training facts; inverse_relations maps direct DICE IDs to inverse IDs.

        Without a mapping every supplied relation is treated as a direct relation.
        Repeated facts and explicitly supplied inverse facts are deduplicated.
        """
        ne = self.num_entities if num_entities is None else num_entities
        nr = self.num_relations if num_relations is None else num_relations
        if ne is None or nr is None:
            raise ValueError('Positive vocabulary sizes are required')
        graph, mapping, num_direct = self.internal_graph(triples, ne, nr, inverse_relations, device=self.device)
        return self.attach_graph(graph, mapping, ne, nr, num_direct)

    def attach_graph(self, graph_triples: torch.Tensor, relation_id_map: torch.Tensor, num_entities: int, num_relations: int,
                     num_direct_relations: int, relation_graph: Any = None) -> 'GraphKGE':
        """Attach an internal graph of ``internal_graph``, for example one that a worker process prepared.

        Args:
            graph_triples: The sorted unique internal facts with technical inverses, int64 ``[E, 3]``.
            relation_id_map: The internal id of every external relation, int64 ``[num_relations]``.
            num_entities: Number of entities.
            num_relations: Number of external relations.
            num_direct_relations: Number of direct internal relations.
            relation_graph: The model's derived graph tensors for this graph, computed elsewhere by the model's own rule
                (ULTRA: ``ultra.relation_graph``); ``None`` derives them here.

        Returns:
            The model.
        """
        if (graph_triples.ndim != 2 or graph_triples.shape[1] != 3 or not len(graph_triples) or tuple(relation_id_map.shape) != (num_relations,)
                or graph_triples.dtype != torch.long or relation_id_map.dtype != torch.long or not 1 <= num_direct_relations <= num_relations):
            raise ValueError(f'{self.name} requires int64 internal graph triples [E, 3] and an int64 relation map of the vocabulary')
        names = ('num_entities', 'num_relations', 'num_direct_relations', 'graph_triples', 'relation_id_map', 'edge_index', 'edge_type')
        previous = {name: getattr(self, name, None) for name in names}
        try:
            self.num_entities, self.num_relations = int(num_entities), int(num_relations)
            self.num_direct_relations = int(num_direct_relations)
            self.graph_triples = to_device(graph_triples, self.device)
            self.relation_id_map = to_device(relation_id_map, self.device)
            self.edge_index, self.edge_type = self.graph_triples[:, [0, 2]].T, self.graph_triples[:, 1]
            if relation_graph is None:
                self._build_relation_graph()
            else:
                self._attach_relation_graph(relation_graph)
        except Exception:
            # A refused relation graph must not leave this graph beside the relation graph of the earlier one.
            for name, value in previous.items():
                setattr(self, name, value)
            raise
        return self

    def _attach_relation_graph(self, relation_graph):
        raise NotImplementedError(f'{self.name} derives its graph tensors itself; attach_graph takes no relation_graph')

    def save_graph(self, path):
        self._require_graph()
        torch.save(dict(version=1, num_entities=self.num_entities, num_relations=self.num_relations,
                        num_direct_relations=self.num_direct_relations,
                        graph_triples=self.graph_triples.cpu(), relation_id_map=self.relation_id_map.cpu()), path)

    def load_graph(self, path):
        if not Path(path).is_file():
            raise FileNotFoundError(f'{self.name} requires its graph artifact: {path}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data.get('version') != 1:
            raise ValueError(f'Unsupported {self.name} graph artifact version')
        if (data['num_entities'], data['num_relations']) != (self.num_entities, self.num_relations):
            raise ValueError(f'{self.name} graph vocabulary does not match the experiment')
        return self.attach_graph(data['graph_triples'], data['relation_id_map'], data['num_entities'], data['num_relations'],
                                 data['num_direct_relations'])

    def load_pretrained(self, path):
        return self.load_checkpoint(torch.load(path, map_location='cpu', weights_only=True))

    def load_checkpoint(self, stored: Mapping[str, Any]) -> Self:
        """Load the weights of a checkpoint that ``torch.load`` read (``load_pretrained`` reads the file).

        Args:
            stored: A state dictionary, or a dictionary with one under ``'model'``; its keys and shapes must equal the
                model's.

        Returns:
            The model.

        Raises:
            ValueError: When the keys or shapes differ from the model's.
        """
        state = stored.get('model', stored)
        expected = self.state_dict()
        if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected if k in state):
            raise ValueError(f'Checkpoint architecture mismatch for {self.name}: {self.checkpoint_hint}')
        self.load_state_dict(state, strict=True)
        return self

    def _require_graph(self) -> tuple[int, int]:
        if self.graph_triples is None or self.num_entities is None or self.num_relations is None:
            raise RuntimeError(f'Attach a training graph with set_graph() before scoring {self.name}')
        return self.num_entities, self.num_relations

    def _convert(self, triples):
        self._require_graph()
        triples = triples.to(device=self.device, dtype=torch.long).clone()
        if triples.numel() and (triples.min() < 0 or triples[..., [0, 2]].max() >= self.num_entities
                              or triples[..., 1].max() >= self.num_relations):
            raise ValueError('Query IDs are outside the graph vocabulary')
        triples[..., 1] = self.relation_id_map[triples[..., 1]]
        return triples

    def _training_edges(self, targets=None, queries=None):
        if not self.training:
            return self.edge_index, self.edge_type
        graph = self.graph_triples
        if queries is not None:
            # Hide all observed positive tails for each query, even for sampled
            # objectives. Candidate lists may include every entity, so they
            # must not be interpreted as a list of targets to remove.
            pair_keys = graph[:, 0] * (2 * self.num_direct_relations) + graph[:, 1]
            qkeys = queries[:, 0] * (2 * self.num_direct_relations) + queries[:, 1]
            targets = graph[torch.isin(pair_keys, qkeys)]
        targets = targets.reshape(-1, 3)
        inverse = targets[:, [2, 1, 0]].clone()
        inverse[:, 1] = (inverse[:, 1] + self.num_direct_relations) % (2 * self.num_direct_relations)
        targets = torch.cat((targets, inverse))
        def keys(t):
            return (t[:, 0] * (2 * self.num_direct_relations) + t[:, 1]) * self.num_entities + t[:, 2]
        keep = ~torch.isin(keys(graph), keys(targets))
        return self.edge_index[:, keep], self.edge_type[keep]

    def _score(self, heads, relations, candidates, query_relations, edges):
        raise NotImplementedError

    def forward_grouped(self, triples, head_prediction=None):
        triples = self._convert(triples)
        h, r, t = triples.unbind(-1)
        if head_prediction is None:
            head_prediction = ~(h == h[:, :1]).all(dim=1)
        elif isinstance(head_prediction, bool):
            head_prediction = torch.full((len(h),), head_prediction, device=h.device)
        if not ((r == r[:, :1]).all() and torch.where(head_prediction, (t == t[:, :1]).all(1), (h == h[:, :1]).all(1)).all()):
            raise ValueError('Each negative group must share a relation and an uncorrupted endpoint')
        edges = self._training_edges(targets=triples)
        heads = torch.where(head_prediction, t[:, 0], h[:, 0])
        relations = (r[:, 0] + head_prediction.long() * self.num_direct_relations) % (2 * self.num_direct_relations)
        candidates = torch.where(head_prediction[:, None], h, t)
        # DICE reciprocal queries share their original direct relation seed.
        # Upstream conditions relation reasoning on the original relation before
        # transforming head corruption to inverse-relation tail prediction.
        return self._score(heads, relations, candidates, r[:, 0] % self.num_direct_relations, edges)

    def forward_query_facts(self, facts: torch.Tensor, head_prediction: bool) -> torch.Tensor:
        """Scores of every entity in the queried position of each fact, on the whole attached graph.

        A fact ``(h, r, t)`` asks for its tail, or with ``head_prediction`` for its head, which is scored as the tail
        of ``(t, inverse of r)``; relation reasoning is conditioned on the direct relation, as in ``forward_grouped``.
        The model scores in its current mode. In training mode ``forward_k_vs_all`` and ``forward_grouped`` hide the
        queried facts' edges from the graph; this method hides none (ProofPFN's pretraining masks the observed answers
        in its loss instead).

        Args:
            facts: External ``(h, r, t)`` ids ``[B, 3]``.
            head_prediction: Score the head of each fact instead of its tail.

        Returns:
            The scores ``[B, num_entities]``.
        """
        num_entities, _ = self._require_graph()
        h, r, t = self._convert(facts).unbind(-1)
        head = torch.full((len(h),), head_prediction, device=h.device)
        nd = self.num_direct_relations
        candidates = torch.arange(num_entities, device=self.device).expand(len(h), -1)
        candidates._dicee_all_entities = True  # type: ignore[attr-defined]  # the candidates are every entity in order
        scores: torch.Tensor = self._score(torch.where(head, t, h), (r + head.long() * nd) % (2 * nd), candidates, r % nd,
                                           (self.edge_index, self.edge_type))
        return scores

    def forward_triples(self, x):
        triples = self._convert(x)
        edges = self._training_edges(targets=triples)
        # Reuse message passing for identical (h,r), without changing query order.
        queries, inverse = triples[:, :2].unique(dim=0, return_inverse=True)
        result = next(self.parameters()).new_empty(len(x))
        for start in range(0, len(queries), self.query_batch_size):
            q = queries[start:start + self.query_batch_size]
            indices = [(inverse == i).nonzero().flatten() for i in range(start, start + len(q))]
            padded = nn.utils.rnn.pad_sequence(indices, batch_first=True, padding_value=-1)
            candidates = triples[padded.clamp_min(0), 2]
            scores = self._score(q[:, 0], q[:, 1], candidates, q[:, 1] % self.num_direct_relations, edges)
            valid = padded >= 0
            result = result.index_copy(0, padded[valid], scores[valid])
        return result

    def forward_k_vs_sample(self, x, target_entity_idx):
        self._require_graph()
        x = x.to(dtype=torch.long)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError('Tail queries must have shape [B, 2] in (head, relation) order')
        if x.numel() and (x.min() < 0 or x[:, 0].max() >= self.num_entities or x[:, 1].max() >= self.num_relations):
            raise ValueError('Query IDs are outside the graph vocabulary')
        # Host queries were validated without a device read; keep their relation
        # IDs on the host so inference caches need no device-to-host copy.
        host_ids = None
        direct = self.relation_conditioning == 'direct'
        if x.device.type == 'cpu' and self.device.type != 'cpu':
            mapped = self._host_relation_map()[x[:, 1]]
            host_ids = (mapped % self.num_direct_relations if direct else mapped).tolist()
        x = to_device(x, self.device)
        queries = torch.stack((x[:, 0], self.relation_id_map[x[:, 1]]), dim=1)
        candidates = target_entity_idx.to(dtype=torch.long)
        if candidates.ndim == 1:
            candidates = candidates.expand(len(x), -1)
        if candidates.ndim != 2 or candidates.shape[0] != len(x):
            raise ValueError('Candidate IDs must have shape [K] or [B, K]')
        all_entities = getattr(target_entity_idx, '_dicee_all_entities', False)
        if not all_entities and candidates.numel() and (candidates.min() < 0 or candidates.max() >= self.num_entities):
            raise ValueError('Candidate IDs are outside the graph vocabulary')
        candidates = candidates.to(device=self.device)
        if all_entities:
            candidates._dicee_all_entities = True
        query_relations = queries[:, 1] % self.num_direct_relations if direct else queries[:, 1]
        if host_ids is not None:
            query_relations._dicee_ids = host_ids
        return self._score(queries[:, 0], queries[:, 1], candidates, query_relations, self._training_edges(queries=queries))

    def _host_relation_map(self):
        """Host copy of the internal relation map, reused while the buffer is unchanged."""
        mapping = self.relation_id_map
        version = tensor_version(mapping)
        cached = getattr(self, '_host_relation_cache', None)
        if cached is None or cached[0] is not mapping or cached[1] != version or version is None:
            cached = mapping, version, mapping.cpu()
            self._host_relation_cache = cached
        return cached[2]

    def forward_k_vs_all(self, x):
        num_entities, _ = self._require_graph()
        candidates = torch.arange(num_entities, device=self.device).expand(len(x), -1)
        candidates._dicee_all_entities = True
        return self.forward_k_vs_sample(x, candidates)

    def forward_k_vs_all_heads(self, x, target_entity_idx=None):
        """Score head candidates for DICE pairs (relation, tail)."""
        num_entities, _ = self._require_graph()
        x = x.to(dtype=torch.long)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError('Head queries must have shape [B, 2] in (relation, tail) order')
        candidates = torch.arange(num_entities, device=self.device) if target_entity_idx is None else target_entity_idx.to(dtype=torch.long)
        if candidates.ndim == 1:
            candidates = candidates.expand(len(x), -1)
        if not self.training:
            if x.numel() and (x.min() < 0 or x[:, 0].max() >= self.num_relations or x[:, 1].max() >= num_entities):
                raise ValueError('Query IDs are outside the graph vocabulary')
            if candidates.ndim != 2 or candidates.shape[0] != len(x):
                raise ValueError('Candidate IDs must have shape [K] or [B, K]')
            if target_entity_idx is not None and candidates.numel() and (candidates.min() < 0 or candidates.max() >= num_entities):
                raise ValueError('Candidate IDs are outside the graph vocabulary')
            x, candidates = x.to(self.device), candidates.to(self.device)
            if target_entity_idx is None:
                candidates._dicee_all_entities = True
            rels = self.relation_id_map[x[:, 0]]
            inverse = (rels + self.num_direct_relations) % (2 * self.num_direct_relations)
            return self._score(x[:, 1], inverse, candidates, rels % self.num_direct_relations,
                               (self.edge_index, self.edge_type))
        x, candidates = x.to(self.device), candidates.to(self.device)
        triples = torch.stack((candidates, x[:, 0, None].expand_as(candidates), x[:, 1, None].expand_as(candidates)), -1)
        return self.forward_grouped(triples, head_prediction=True)

    def forward(self, x, y_idx=None):
        if isinstance(x, tuple):
            return self.forward_k_vs_sample(*x)
        if y_idx is not None:
            return self.forward_k_vs_sample(x, y_idx)
        if x.ndim == 3:
            return self.forward_grouped(x)
        if x.ndim == 2 and x.shape[1] == 2:
            return self.forward_k_vs_all(x)
        if x.ndim == 2 and x.shape[1] == 3:
            return self.forward_triples(x)
        raise ValueError('Expected [B,3] triples, [B,2] queries, or [B,K,3] negative groups')


class RelationGraphKGE(GraphKGE):
    """Shared relation prediction API with (head, tail) query pairs."""

    def _relation_score(self, pairs, candidates, edges):
        raise NotImplementedError

    def forward_grouped(self, triples, head_prediction=None):
        if head_prediction is not None:
            raise ValueError(f"{self.name} groups must corrupt relations, with fixed head and tail")
        triples = self._convert(triples)
        if not (triples[..., [0, 2]] == triples[:, :1, [0, 2]]).all():
            raise ValueError(f"{self.name} groups must share both endpoints")
        return self._relation_score(triples[:, 0, [0, 2]], triples[..., 1], self._training_edges(targets=triples))

    def forward_triples(self, x):
        triples = self._convert(x)
        pairs, inverse = triples[:, [0, 2]].unique(dim=0, return_inverse=True)
        edges = self._training_edges(targets=triples)
        scores = self._relation_score(pairs, self.relation_id_map.expand(len(pairs), -1), edges)
        # Scores are in external vocabulary order, so gather with original IDs.
        return scores[inverse, x[:, 1].to(self.device, dtype=torch.long)]

    def forward_k_vs_sample(self, x, target_entity_idx):
        """Score relation candidates [K] or [B,K] for (head, tail) pairs."""
        self._require_graph()
        pairs = x.to(device=self.device, dtype=torch.long)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Relation queries must have shape [B, 2] in (head, tail) order")
        if pairs.numel() and (pairs.min() < 0 or pairs.max() >= self.num_entities):
            raise ValueError("Query IDs are outside the graph vocabulary")
        candidates = target_entity_idx.to(device=self.device, dtype=torch.long)
        if candidates.ndim == 1:
            candidates = candidates.expand(len(pairs), -1)
        if candidates.ndim != 2 or candidates.shape[0] != len(pairs):
            raise ValueError("Candidate IDs must have shape [K] or [B, K]")
        if candidates.numel() and (candidates.min() < 0 or candidates.max() >= self.num_relations):
            raise ValueError("Candidate IDs are outside the graph vocabulary")
        targets = None
        if self.training:
            keys = self.graph_triples[:, 0] * self.num_entities + self.graph_triples[:, 2]
            query_keys = pairs[:, 0] * self.num_entities + pairs[:, 1]
            targets = self.graph_triples[torch.isin(keys, query_keys)]
        return self._relation_score(pairs, self.relation_id_map[candidates], self._training_edges(targets=targets))

    def forward_k_vs_all(self, x):
        _, num_relations = self._require_graph()
        return self.forward_k_vs_sample(x, torch.arange(num_relations, device=self.device))

    forward_k_vs_all_relations = forward_k_vs_all

    def forward_k_vs_all_heads(self, x, target_entity_idx=None):
        num_entities, _ = self._require_graph()
        x = x.to(self.device, dtype=torch.long)
        candidates = (torch.arange(num_entities, device=self.device) if target_entity_idx is None
                      else target_entity_idx.to(self.device, dtype=torch.long))
        if candidates.ndim == 1:
            candidates = candidates.expand(len(x), -1)
        triples = torch.stack((candidates, x[:, 0, None].expand_as(candidates), x[:, 1, None].expand_as(candidates)), -1)
        return self.forward_triples(triples.reshape(-1, 3)).reshape(candidates.shape)
