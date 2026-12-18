"""T010 frozen T009 graph loading, skill-level shuffles and weighted indexes.

The source graph is read-only.  A shuffle is performed once at skill level for
each graph seed and copied to every target context; the numerical index is the
derived per-context directed view whose destination weights are normalized in
float64 and stored as FP32 execution coefficients.
"""

from __future__ import annotations

import itertools
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from benchmark.nograph_baseline import protocol as p01
from benchmark.occupation_skill_graph.data import (
    array_sha256 as t009_array_sha256,
    canonical_key_sha256 as t009_canonical_key_sha256,
    grid_keys,
    validate_complete_grid,
)

from . import artifacts
from . import protocol
from .data import validate_canonical_grid

__all__ = [
    "GraphError",
    "GraphShuffleError",
    "ControlSetError",
    "SkillGraph",
    "FrozenGraph",
    "ShuffledSkillGraph",
    "ControlSet",
    "WeightedNeighborIndex",
    "load_frozen_graph",
    "load_frozen_cosine_graph",
    "frozen_graph_from_arrays",
    "write_t009_fixture",
    "shuffle_skill_graph",
    "validate_control_set",
    "build_control_set",
    "build_weighted_index",
    "build_weighted_indexes",
    "save_weighted_index",
    "read_weighted_index",
    "prepare_graph_cache",
    "edge_overlap",
    "skills_sha256",
    "array_file_identity",
]

FORMAL_T009_TARGET_KEYS_SHA256 = (
    "8928c4f21d4585d4dc79811e72d0c733649fa525ef900fb8db25328d7f9cb6fa"
)
FORMAL_T009_TARGET_SKILLS_SHA256 = protocol.T009_SKILLS_ARRAY_SHA256
SHUFFLE_ALGORITHM = "skill-level-undirected-slot-swap"
SHUFFLE_ALGORITHM_VERSION = 1
SHUFFLE_SUCCESS_FACTOR = 10
SHUFFLE_ATTEMPT_FACTOR = 100


class GraphError(protocol.ProtocolError):
    """Frozen graph evidence is missing, corrupt or violates the contract."""


class GraphShuffleError(GraphError):
    """A shuffle could not attain or preserve its frozen invariants."""

    def __init__(self, message: str, audit: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.audit = dict(audit or {})


class ControlSetError(GraphError):
    """The four graph edge sets are not pairwise distinct or one audit failed."""

    def __init__(self, message: str, audit: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.audit = dict(audit or {})


def skills_sha256(skills: np.ndarray) -> str:
    return t009_array_sha256(np.asarray(skills, dtype=np.int64))


def array_file_identity(path: Path) -> Dict[str, Any]:
    array = _load_npy(path)
    return {
        "path": str(path),
        "file_sha256": protocol.sha256_file(path),
        "array_sha256": t009_array_sha256(array),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }


def _load_npy(path: Path) -> np.ndarray:
    try:
        loaded = np.load(path, allow_pickle=False)
        if hasattr(loaded, "files"):
            with loaded as bundle:
                if len(bundle.files) != 1:
                    raise GraphError(f"{path} does not contain exactly one array")
                return np.asarray(bundle[bundle.files[0]])
        return np.asarray(loaded)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise GraphError(f"cannot read NumPy array {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# skill graph records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkillGraph:
    """A canonical undirected skill-level graph; edge_index holds positions."""

    skills: np.ndarray
    edge_index: np.ndarray
    edge_score: np.ndarray
    label: str
    seed: Optional[int] = None
    audit: Dict[str, Any] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return int(self.skills.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edge_index.shape[0])

    @property
    def directed_edge_count(self) -> int:
        return int(self.edge_count * 2)

    def identity_payload(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "seed": None if self.seed is None else int(self.seed),
            "skills": self.node_count,
            "edges": self.edge_count,
            "skills_sha256": skills_sha256(self.skills),
            "edge_index_sha256": t009_array_sha256(self.edge_index),
            "edge_score_sha256": t009_array_sha256(self.edge_score),
        }

    def identity_id(self) -> str:
        return protocol.content_sha256(self.identity_payload())

    def edge_skills(self) -> np.ndarray:
        return np.ascontiguousarray(self.skills[self.edge_index])

    def skill_coverage(self) -> np.ndarray:
        mask = np.zeros(self.node_count, dtype=np.bool_)
        if self.edge_count:
            mask[np.unique(self.edge_index.reshape(-1))] = True
        return np.ascontiguousarray(mask)


@dataclass(frozen=True)
class FrozenGraph:
    """Verified T009 cosine graph plus the verified r0 target identity."""

    source: SkillGraph
    contexts: np.ndarray
    target_skills: np.ndarray
    target_keys: np.ndarray
    identity: Dict[str, Any]
    formal: bool

    @property
    def skills(self) -> np.ndarray:
        return self.source.skills

    @property
    def edge_index(self) -> np.ndarray:
        return self.source.edge_index

    @property
    def edge_score(self) -> np.ndarray:
        return self.source.edge_score

    @property
    def node_count(self) -> int:
        return int(self.target_keys.shape[0])

    @property
    def edge_count(self) -> int:
        return self.source.edge_count

    @property
    def directed_edge_count(self) -> int:
        return self.source.directed_edge_count

    def identity_payload(self) -> Dict[str, Any]:
        return dict(self.identity)

    def identity_id(self) -> str:
        return protocol.content_sha256(self.identity)

    def skill_coverage(self) -> np.ndarray:
        return self.source.skill_coverage()


@dataclass(frozen=True)
class ShuffledSkillGraph:
    skills: np.ndarray
    edge_index: np.ndarray
    edge_score: np.ndarray
    seed: int
    audit: Dict[str, Any]
    strength_source: np.ndarray
    strength_shuffled: np.ndarray

    @property
    def node_count(self) -> int:
        return int(self.skills.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edge_index.shape[0])

    @property
    def directed_edge_count(self) -> int:
        return int(self.edge_count * 2)

    @property
    def label(self) -> str:
        return f"shuffled_cosine-g{self.seed}"

    def as_skill_graph(self) -> SkillGraph:
        return SkillGraph(
            skills=self.skills,
            edge_index=self.edge_index,
            edge_score=self.edge_score,
            label=self.label,
            seed=self.seed,
            audit=dict(self.audit),
        )

    def identity_payload(self) -> Dict[str, Any]:
        return self.as_skill_graph().identity_payload() | {
            "algorithm": SHUFFLE_ALGORITHM,
            "algorithm_version": SHUFFLE_ALGORITHM_VERSION,
            "audit_id": self.audit.get("audit_id"),
        }

    def identity_id(self) -> str:
        return protocol.content_sha256(self.identity_payload())


@dataclass
class ControlSet:
    source: SkillGraph
    controls: Tuple[ShuffledSkillGraph, ...]
    audit: Dict[str, Any]

    @property
    def by_seed(self) -> Dict[int, ShuffledSkillGraph]:
        return {int(control.seed): control for control in self.controls}


# ---------------------------------------------------------------------------
# frozen T009 loader
# ---------------------------------------------------------------------------


_REQUIRED_ARTIFACTS = (
    "artifacts/skills.npy",
    "artifacts/source.json",
    "artifacts/candidates/cosine/edge_index.npy",
    "artifacts/candidates/cosine/edge_score.npy",
    "artifacts/candidates/cosine/graph-hashes.json",
    "artifacts/candidates/cosine/structure.json",
    "artifacts/targets/r0/keys.npy",
    "artifacts/targets/r0/skills.npy",
    "artifacts/targets/r0/contexts.npy",
    "artifacts/targets/r0/mapping_cosine.json.json",
    "artifacts/targets/r0/population.json.json",
)


def _read_json_object(path: Path) -> Dict[str, Any]:
    try:
        payload = artifacts.read_json(path)
    except protocol.ProtocolError as exc:
        raise GraphError(str(exc)) from exc
    return payload


def _manifest_entry(manifest: Mapping[str, Any], relative: str) -> str:
    files = manifest.get("files")
    if not isinstance(files, Mapping) or relative not in files:
        raise GraphError(f"T009 manifest does not list required artifact {relative}")
    digest = files[relative]
    if not isinstance(digest, str) or len(digest) != 64:
        raise GraphError(f"T009 manifest has an invalid digest for {relative}")
    return digest


def _check_file_digest(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise GraphError(f"required frozen T009 file is missing: {label} ({path})")
    actual = protocol.sha256_file(path)
    if actual != expected:
        raise GraphError(
            f"frozen T009 file digest differs for {label}: "
            f"expected {expected}, got {actual}"
        )


def _validate_skill_array(skills: np.ndarray, label: str) -> np.ndarray:
    value = np.asarray(skills)
    if value.ndim != 1 or value.size == 0:
        raise GraphError(f"{label}: skill table must be a nonempty 1-D array")
    if value.dtype.kind not in {"i", "u"}:
        raise GraphError(f"{label}: skill ids must be integers, got {value.dtype}")
    ids = np.ascontiguousarray(value.astype(np.int64))
    if ids.min() < 0:
        raise GraphError(f"{label}: skill ids must be nonnegative")
    if np.unique(ids).size != ids.size:
        raise GraphError(f"{label}: duplicate skill id")
    if not np.array_equal(ids, np.sort(ids)):
        raise GraphError(f"{label}: skill ids are not in canonical ascending order")
    return ids


def _validate_edges_and_scores(
    edge_index: np.ndarray,
    edge_score: np.ndarray,
    node_count: int,
    *,
    formal: bool,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(edge_index)
    scores = np.asarray(edge_score)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise GraphError(f"{label}: edge_index must be [E, 2], got {edges.shape}")
    if edges.dtype.kind not in {"i", "u"}:
        raise GraphError(f"{label}: edge_index must contain integer skill positions")
    if edges.size and (edges.min() < 0 or edges.max() >= node_count):
        raise GraphError(f"{label}: edge_index endpoint falls outside the skill table")
    if edges.shape[0] and np.any(edges[:, 0] == edges[:, 1]):
        raise GraphError(f"{label}: graph contains a self-edge")
    if edges.shape[0] and np.any(edges[:, 0] > edges[:, 1]):
        raise GraphError(f"{label}: edge pairs are not in small-endpoint canonical order")
    if edges.shape[0] != np.unique(edges, axis=0).shape[0]:
        raise GraphError(f"{label}: graph contains duplicate undirected edges")
    if edges.shape[0] > 1:
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        if not np.array_equal(order, np.arange(edges.shape[0])):
            raise GraphError(f"{label}: edge_index is not lexicographically sorted")
    if scores.ndim != 1 or scores.shape[0] != edges.shape[0]:
        raise GraphError(
            f"{label}: edge_score length {scores.shape} does not match edges {edges.shape}"
        )
    if scores.dtype != np.float64:
        raise GraphError(
            f"{label}: original edge_score must be float64, got {scores.dtype}"
        )
    if not np.isfinite(scores).all():
        raise GraphError(f"{label}: edge_score contains NaN or infinity")
    if (scores <= 0).any():
        raise GraphError(f"{label}: edge_score must be strictly positive")
    if formal and (scores > 1.0).any():
        raise GraphError(f"{label}: cosine edge_score exceeds 1.0")
    return (
        np.ascontiguousarray(edges.astype(np.int64)),
        np.ascontiguousarray(scores, dtype=np.float64),
    )


def load_frozen_graph(
    run_dir: Optional[Path] = None,
    *,
    formal: bool = True,
    expected_manifest_sha256: Optional[str] = None,
    expected_edge_index_sha256: Optional[str] = None,
    expected_edge_score_sha256: Optional[str] = None,
    expected_skills_sha256: Optional[str] = None,
    expected_target_keys_sha256: Optional[str] = None,
) -> FrozenGraph:
    """Read and verify the frozen T009 cosine artifacts and r0 mapping."""
    root = (
        Path(run_dir)
        if run_dir is not None
        else protocol.REPO_ROOT / "research" / "runs" / protocol.T009_RUN_ID
    )
    manifest_path = root / "artifacts-sha256.json"
    manifest = _read_json_object(manifest_path)
    manifest_file_sha = protocol.sha256_file(manifest_path)
    if formal:
        expected_manifest_sha256 = protocol.T009_ARTIFACTS_MANIFEST_SHA256
        expected_edge_index_sha256 = protocol.T009_EDGE_INDEX_ARRAY_SHA256
        expected_edge_score_sha256 = protocol.T009_EDGE_SCORE_ARRAY_SHA256
        expected_skills_sha256 = protocol.T009_SKILLS_ARRAY_SHA256
        expected_target_keys_sha256 = FORMAL_T009_TARGET_KEYS_SHA256
    if expected_manifest_sha256 is not None and manifest_file_sha != expected_manifest_sha256:
        raise GraphError(
            "T009 artifacts-sha256.json file digest differs: "
            f"expected {expected_manifest_sha256}, got {manifest_file_sha}"
        )
    if manifest.get("algorithm") != "sha256":
        raise GraphError("T009 manifest is not an sha256 artifact manifest")
    paths: Dict[str, Path] = {}
    for relative in _REQUIRED_ARTIFACTS:
        expected = _manifest_entry(manifest, relative)
        path = root / relative
        _check_file_digest(path, expected, relative)
        paths[relative] = path

    skills = _validate_skill_array(_load_npy(paths["artifacts/skills.npy"]), "cosine skills")
    edges = _load_npy(paths["artifacts/candidates/cosine/edge_index.npy"])
    scores = _load_npy(paths["artifacts/candidates/cosine/edge_score.npy"])
    edges, scores = _validate_edges_and_scores(
        edges, scores, skills.shape[0], formal=formal, label="cosine"
    )
    if expected_edge_index_sha256 is not None:
        actual = t009_array_sha256(edges)
        if actual != expected_edge_index_sha256:
            raise GraphError(
                f"T009 edge_index canonical array SHA256 differs: expected "
                f"{expected_edge_index_sha256}, got {actual}"
            )
    if expected_edge_score_sha256 is not None:
        actual = t009_array_sha256(scores)
        if actual != expected_edge_score_sha256:
            raise GraphError(
                f"T009 edge_score canonical array SHA256 differs: expected "
                f"{expected_edge_score_sha256}, got {actual}"
            )
    if expected_skills_sha256 is not None:
        actual = skills_sha256(skills)
        if actual != expected_skills_sha256:
            raise GraphError(
                f"T009 skills canonical array SHA256 differs: expected "
                f"{expected_skills_sha256}, got {actual}"
            )

    hashes = _read_json_object(paths["artifacts/candidates/cosine/graph-hashes.json"])
    payload = hashes.get("payload")
    if not isinstance(payload, Mapping):
        raise GraphError("cosine graph-hashes.json has no payload object")
    if payload.get("edge_index") != t009_array_sha256(edges):
        raise GraphError("graph-hashes.json edge_index payload hash differs from the array")
    if payload.get("edge_score") != t009_array_sha256(scores):
        raise GraphError("graph-hashes.json edge_score payload hash differs from the array")

    source = _read_json_object(paths["artifacts/source.json"])
    if source.get("mode") != protocol.MODE:
        raise GraphError(f"T009 source mode is {source.get('mode')!r}, expected count")
    if source.get("source_data_name") != "r2":
        raise GraphError("T009 source_data_name must be r2")
    if source.get("key_columns") != ["r2_id", "skill_id"]:
        raise GraphError("T009 source key columns differ from (r2_id, skill_id)")
    training_identity = source.get("training_content_identity") or {}
    if training_identity.get("months") != list(p01.TRAIN_OBSERVATION_MONTHS):
        raise GraphError(
            "T009 source training months do not match the frozen 2021-01..2023-03 split"
        )
    if training_identity.get("includes_held_out_months") is not False:
        raise GraphError("T009 source reports held-out months in its training identity")
    if training_identity.get("includes_training_months") is not True:
        raise GraphError("T009 source training identity does not include the months")
    dimensions = source.get("dimensions") or {}
    if int(dimensions.get("training_months", -1)) != 27:
        raise GraphError("T009 source did not declare 27 training months")
    if formal and source.get("fixture") is not False:
        raise GraphError("formal T010 graph inputs may not be a T009 fixture")
    structure = _read_json_object(paths["artifacts/candidates/cosine/structure.json"])
    if structure.get("candidate") != "cosine":
        raise GraphError("T009 structure.json is not the cosine candidate")
    if structure.get("source_training_content_sha256") != training_identity.get("sha256"):
        raise GraphError("T009 structure source training identity differs from source.json")
    if int(structure.get("top_k", -1)) != 10:
        raise GraphError("T009 cosine structure is not the frozen top-k=10 graph")

    contexts_raw = _load_npy(paths["artifacts/targets/r0/contexts.npy"])
    target_skills_raw = _load_npy(paths["artifacts/targets/r0/skills.npy"])
    target_keys = _load_npy(paths["artifacts/targets/r0/keys.npy"])
    if contexts_raw.ndim != 1 or contexts_raw.dtype.kind not in {"i", "u"}:
        raise GraphError("T009 r0 contexts must be a 1-D integer array")
    contexts = np.ascontiguousarray(contexts_raw.astype(np.int64))
    if contexts.size == 0 or np.any(contexts[1:] <= contexts[:-1]):
        raise GraphError("T009 r0 contexts must be nonempty, unique and ascending")
    target_skills = _validate_skill_array(target_skills_raw, "r0 target skills")
    if not np.array_equal(target_skills, skills):
        missing = np.setdiff1d(skills, target_skills)
        extra = np.setdiff1d(target_skills, skills)
        raise GraphError(
            "T009 r0 skill population does not equal the source skill table; "
            f"missing={missing[:5].tolist()} extra={extra[:5].tolist()}"
        )
    if target_keys.ndim != 2 or target_keys.shape != (
        int(contexts.size * target_skills.size), 2
    ):
        raise GraphError(
            "T009 r0 keys must be the complete [contexts*skills, 2] grid, got "
            f"{target_keys.shape}"
        )
    target_keys = np.ascontiguousarray(target_keys.astype(np.int64))
    expected_grid = grid_keys(contexts, target_skills)
    if not np.array_equal(target_keys, expected_grid):
        raise GraphError(
            "T009 r0 keys are not the complete canonical (r0_id, skill_id) grid"
        )
    target_keys_sha = t009_canonical_key_sha256(target_keys)
    if expected_target_keys_sha256 is not None and target_keys_sha != expected_target_keys_sha256:
        raise GraphError(
            "T009 r0 canonical target key SHA256 differs: expected "
            f"{expected_target_keys_sha256}, got {target_keys_sha}"
        )
    mapping = _read_json_object(paths["artifacts/targets/r0/mapping_cosine.json.json"])
    if mapping.get("data_name") != "r0":
        raise GraphError("T009 mapping is not for r0")
    if mapping.get("target_keys_sha256") != target_keys_sha:
        raise GraphError("T009 mapping target key SHA256 differs")
    if mapping.get("shared_edge_pairs_sha256") != t009_array_sha256(edges):
        raise GraphError("T009 mapping shared edge pair SHA256 differs")
    if mapping.get("shared_edge_scores_sha256") != t009_array_sha256(scores):
        raise GraphError("T009 mapping shared edge score SHA256 differs")
    if int(mapping.get("contexts", -1)) != int(contexts.size):
        raise GraphError("T009 mapping context count differs from target contexts")
    if int(mapping.get("skills", -1)) != int(target_skills.size):
        raise GraphError("T009 mapping skill count differs from target skills")
    if mapping.get("context_ids") != [int(value) for value in contexts.tolist()]:
        raise GraphError("T009 mapping context ids differ from target contexts")
    if mapping.get("cross_context_edges") != 0:
        raise GraphError("T009 mapping reports cross-context edges")
    if mapping.get("target_demand_filtering") is not False or mapping.get("target_value_columns_read") is not False:
        raise GraphError("T009 mapping must use only the complete target key grid")
    if mapping.get("undirected_edges_per_context") != int(edges.shape[0]):
        raise GraphError("T009 mapping undirected edge count differs from the graph")
    directed_per_context = int(edges.shape[0] * 2)
    if mapping.get("directed_expansions_per_context") != directed_per_context:
        raise GraphError("T009 mapping directed expansion count differs")
    if mapping.get("total_undirected_context_edges") != int(edges.shape[0] * contexts.size):
        raise GraphError("T009 mapping total undirected expansion differs")
    if mapping.get("total_directed_expansions") != int(directed_per_context * contexts.size):
        raise GraphError("T009 mapping total directed expansion differs")
    if mapping.get("per_context_undirected_edges") != [int(edges.shape[0])] * int(contexts.size):
        raise GraphError("T009 mapping per-context undirected counts differ")
    if mapping.get("per_context_directed_expansions") != [directed_per_context] * int(contexts.size):
        raise GraphError("T009 mapping per-context directed counts differ")
    population = _read_json_object(paths["artifacts/targets/r0/population.json.json"])
    if population.get("status") != "ok" or int(population.get("contexts", -1)) != int(contexts.size):
        raise GraphError("T009 r0 target population audit did not pass")
    if population.get("data_name") != "r0" or int(population.get("skills", -1)) != int(target_skills.size):
        raise GraphError("T009 r0 target population identity differs")
    if population.get("source_skills_sha256") != skills_sha256(skills):
        raise GraphError("T009 target population source skill digest differs")
    if population.get("target_skills_sha256") != t009_array_sha256(target_skills):
        raise GraphError("T009 target population target skill digest differs")
    per_context = population.get("per_context") or {}
    if len(per_context) != int(contexts.size):
        raise GraphError("T009 target population per-context report is incomplete")
    for context in contexts.tolist():
        entry = per_context.get(str(int(context)))
        if not isinstance(entry, Mapping):
            raise GraphError(f"T009 target population omits context {context}")
        if int(entry.get("skills", -1)) != int(target_skills.size) or int(entry.get("keys", -1)) != int(target_skills.size):
            raise GraphError(f"T009 target population context {context} is not the complete skill set")

    if formal:
        if skills.shape[0] != protocol.T009_NODES:
            raise GraphError(
                f"formal T009 skill count {skills.shape[0]} != {protocol.T009_NODES}"
            )
        if edges.shape[0] != protocol.T009_UNDIRECTED_EDGES:
            raise GraphError(
                f"formal T009 undirected edge count {edges.shape[0]} != "
                f"{protocol.T009_UNDIRECTED_EDGES}"
            )
        if int(contexts.size) != 1 or int(contexts[0]) != 0:
            raise GraphError("formal r0 graph must have exactly context 0")
        if target_skills_sha256_from_ids(target_skills) != FORMAL_T009_TARGET_SKILLS_SHA256:
            raise GraphError("formal T009 target skill array digest differs")

    identity = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "manifest_sha256": manifest_file_sha,
        "skills": int(skills.shape[0]),
        "skills_sha256": skills_sha256(skills),
        "edges": int(edges.shape[0]),
        "directed_edges_total": int(edges.shape[0] * 2 * contexts.size),
        "directed_edges_per_context": directed_per_context,
        "edge_index_sha256": t009_array_sha256(edges),
        "edge_score_sha256": t009_array_sha256(scores),
        "target_contexts": [int(value) for value in contexts.tolist()],
        "target_skills_sha256": t009_array_sha256(target_skills),
        "target_keys_sha256": target_keys_sha,
        "target_keys": int(target_keys.shape[0]),
        "source_training_content_sha256": training_identity.get("sha256"),
        "training_months": list(p01.TRAIN_OBSERVATION_MONTHS),
        "main_split_cutoff": p01.TRAIN_OBSERVATION_MONTHS[-1],
        "graph_source": "T009 frozen cosine artifacts",
        "fixture": bool(source.get("fixture", False)),
        "mapping": "each canonical skill edge is copied into every target context in both directions with unchanged float64 score",
        "algorithm": "T009 cosine top-k=10 undirected union",
        "formal": bool(formal),
    }
    source_graph = SkillGraph(
        skills=np.ascontiguousarray(skills, dtype=np.int64),
        edge_index=np.ascontiguousarray(edges, dtype=np.int64),
        edge_score=np.ascontiguousarray(scores, dtype=np.float64),
        label="cosine",
        seed=None,
        audit={},
    )
    return FrozenGraph(
        source=source_graph,
        contexts=contexts,
        target_skills=target_skills,
        target_keys=target_keys,
        identity=identity,
        formal=bool(formal),
    )


def target_skills_sha256_from_ids(skills: np.ndarray) -> str:
    return t009_array_sha256(np.asarray(skills, dtype=np.int64))


load_frozen_cosine_graph = load_frozen_graph


# ---------------------------------------------------------------------------
# fixture construction (kept in this package so tests never touch another task)
# ---------------------------------------------------------------------------


def frozen_graph_from_arrays(
    skills: Sequence[int],
    edges: Sequence[Sequence[int]],
    scores: Sequence[float],
    *,
    contexts: Sequence[int] = (0,),
    label: str = "cosine",
) -> FrozenGraph:
    """Build a T010 fixture FrozenGraph directly from canonical arrays."""
    skill_array = _validate_skill_array(np.asarray(skills, dtype=np.int64), "fixture skills")
    edge_array, score_array = _validate_edges_and_scores(
        np.asarray(edges, dtype=np.int64),
        np.asarray(scores, dtype=np.float64),
        skill_array.shape[0],
        formal=False,
        label="fixture cosine",
    )
    context_array = np.asarray(contexts, dtype=np.int64)
    if context_array.ndim != 1 or context_array.size == 0 or np.any(context_array[1:] <= context_array[:-1]):
        raise GraphError("fixture contexts must be nonempty, unique and ascending")
    keys = grid_keys(context_array, skill_array)
    identity = {
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "manifest_sha256": "fixture-manifest",
        "skills": int(skill_array.size),
        "skills_sha256": skills_sha256(skill_array),
        "edges": int(edge_array.shape[0]),
        "directed_edges_total": int(edge_array.shape[0] * 2 * context_array.size),
        "directed_edges_per_context": int(edge_array.shape[0] * 2),
        "edge_index_sha256": t009_array_sha256(edge_array),
        "edge_score_sha256": t009_array_sha256(score_array),
        "target_contexts": [int(value) for value in context_array.tolist()],
        "target_skills_sha256": t009_array_sha256(skill_array),
        "target_keys_sha256": t009_canonical_key_sha256(keys),
        "target_keys": int(keys.shape[0]),
        "source_training_content_sha256": "fixture-source",
        "training_months": list(p01.TRAIN_OBSERVATION_MONTHS),
        "main_split_cutoff": p01.TRAIN_OBSERVATION_MONTHS[-1],
        "graph_source": "in-memory T010 fixture",
        "fixture": True,
        "mapping": "each canonical skill edge is copied into every target context in both directions with unchanged float64 score",
        "algorithm": "T009 cosine top-k=10 undirected union",
        "formal": False,
        "label": label,
    }
    source = SkillGraph(
        skills=skill_array,
        edge_index=edge_array,
        edge_score=score_array,
        label=label,
        seed=None,
        audit={},
    )
    return FrozenGraph(
        source=source,
        contexts=context_array,
        target_skills=np.ascontiguousarray(skill_array),
        target_keys=np.ascontiguousarray(keys, dtype=np.int64),
        identity=identity,
        formal=False,
    )


def write_t009_fixture(
    root: Path,
    skills: Sequence[int],
    edges: Sequence[Sequence[int]],
    scores: Sequence[float],
    *,
    contexts: Sequence[int] = (0,),
    fixture: bool = True,
    manifest_override: Optional[str] = None,
    array_digest_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a small T009-shaped artifact tree used by T010 tests.

    The produced manifest is a normal sha256 file list so ``load_frozen_graph``
    performs exactly the same checks on it (with formal pins disabled).  The
    helper is fixture code only and never writes a formal run directory.
    """
    root = Path(root)
    artifacts_root = root / "artifacts"
    (artifacts_root / "candidates" / "cosine").mkdir(parents=True, exist_ok=True)
    (artifacts_root / "targets" / "r0").mkdir(parents=True, exist_ok=True)
    skill_array = np.asarray(skills, dtype=np.int64)
    edge_array = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    score_array = np.asarray(scores, dtype=np.float64)

    def save_npy(relative: str, array: np.ndarray) -> None:
        path = root / relative
        with open(path, "wb") as handle:
            np.save(handle, np.asarray(array))
        return None

    save_npy("artifacts/skills.npy", skill_array)
    save_npy("artifacts/candidates/cosine/edge_index.npy", edge_array)
    save_npy("artifacts/candidates/cosine/edge_score.npy", score_array)
    contexts_array = np.asarray(contexts, dtype=np.int64)
    save_npy("artifacts/targets/r0/contexts.npy", contexts_array)
    save_npy("artifacts/targets/r0/skills.npy", skill_array)
    keys = grid_keys(contexts_array, skill_array)
    save_npy("artifacts/targets/r0/keys.npy", keys)
    (artifacts_root / "candidates" / "cosine" / "graph-hashes.json").write_text(
        json.dumps(
            {
                "payload": {
                    "edge_index": (
                        array_digest_override
                        if array_digest_override is not None
                        else t009_array_sha256(edge_array)
                    ),
                    "edge_score": t009_array_sha256(score_array),
                }
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    training_identity = {
        "sha256": "fixture-training-content",
        "months": list(p01.TRAIN_OBSERVATION_MONTHS),
        "includes_held_out_months": False,
        "includes_training_months": True,
    }
    (artifacts_root / "source.json").write_text(
        json.dumps(
            {
                "fixture": bool(fixture),
                "mode": protocol.MODE,
                "source_data_name": "r2",
                "key_columns": ["r2_id", "skill_id"],
                "training_content_identity": training_identity,
                "dimensions": {"training_months": 27},
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (artifacts_root / "candidates" / "cosine" / "structure.json").write_text(
        json.dumps(
            {
                "candidate": "cosine",
                "top_k": 10,
                "source_training_content_sha256": training_identity["sha256"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    edge_hash = t009_array_sha256(edge_array)
    score_hash = t009_array_sha256(score_array)
    mapping = {
        "data_name": "r0",
        "contexts": int(contexts_array.size),
        "skills": int(skill_array.size),
        "context_ids": [int(value) for value in contexts_array.tolist()],
        "undirected_edges_per_context": int(edge_array.shape[0]),
        "directed_expansions_per_context": int(edge_array.shape[0] * 2),
        "total_undirected_context_edges": int(edge_array.shape[0] * contexts_array.size),
        "total_directed_expansions": int(edge_array.shape[0] * 2 * contexts_array.size),
        "per_context_undirected_edges": [int(edge_array.shape[0])] * int(contexts_array.size),
        "per_context_directed_expansions": [int(edge_array.shape[0] * 2)] * int(contexts_array.size),
        "shared_edge_pairs_sha256": edge_hash,
        "shared_edge_scores_sha256": score_hash,
        "target_keys_sha256": t009_canonical_key_sha256(keys),
        "cross_context_edges": 0,
        "target_demand_filtering": False,
        "target_value_columns_read": False,
    }
    (artifacts_root / "targets" / "r0" / "mapping_cosine.json.json").write_text(
        json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8"
    )
    (artifacts_root / "targets" / "r0" / "population.json.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "data_name": "r0",
                "contexts": int(contexts_array.size),
                "skills": int(skill_array.size),
                "source_skills_sha256": skills_sha256(skill_array),
                "target_skills_sha256": t009_array_sha256(skill_array),
                "per_context": {
                    str(int(context)): {
                        "skills": int(skill_array.size),
                        "keys": int(skill_array.size),
                    }
                    for context in contexts_array.tolist()
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    files: Dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "artifacts-sha256.json":
            relative = path.relative_to(root).as_posix()
            if relative.startswith("artifacts/"):
                files[relative] = protocol.sha256_file(path)
    manifest = {"algorithm": "sha256", "files": files}
    manifest_path = root / "artifacts-sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "root": root,
        "manifest_sha256": manifest_override
        or protocol.sha256_file(manifest_path),
        "source_sha256": edge_hash,
        "score_sha256": score_hash,
    }


# ---------------------------------------------------------------------------
# skill-level PCG64 shuffle
# ---------------------------------------------------------------------------


def _edge_set(edges: np.ndarray) -> set:
    return {(int(a), int(b)) for a, b in np.asarray(edges).reshape(-1, 2).tolist()}


def _degrees(edges: np.ndarray, nodes: int) -> np.ndarray:
    values = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if values.size == 0:
        return np.zeros(nodes, dtype=np.int64)
    endpoints = np.concatenate([values[:, 0], values[:, 1]])
    return np.bincount(endpoints, minlength=nodes).astype(np.int64)


def _strength(edges: np.ndarray, scores: np.ndarray, nodes: int) -> np.ndarray:
    values = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    result = np.zeros(nodes, dtype=np.float64)
    if values.size:
        np.add.at(result, values[:, 0], np.asarray(scores, dtype=np.float64))
        np.add.at(result, values[:, 1], np.asarray(scores, dtype=np.float64))
    return result


def edge_overlap(left: np.ndarray, right: np.ndarray) -> Dict[str, Any]:
    """Compare unordered edge sets with explicit denominators."""
    a = _edge_set(left)
    b = _edge_set(right)
    common = len(a & b)
    union = len(a | b)
    return {
        "left_edges": len(a),
        "right_edges": len(b),
        "intersection": common,
        "union": union,
        "overlap_fraction_of_left": (common / len(a)) if a else None,
        "overlap_fraction_of_right": (common / len(b)) if b else None,
        "jaccard": (common / union) if union else None,
        "denominator_note": "overlap_fraction_of_left uses the left edge count; jaccard uses the union",
    }


def _shuffle_audit(
    graph: SkillGraph,
    seed: int,
    edges: np.ndarray,
    scores: np.ndarray,
    *,
    successes: int,
    attempts: int,
    rejected_no_endpoints: int,
    rejected_duplicate: int,
    success_target: int,
    attempt_limit: int,
    permutation_digest: str,
) -> Dict[str, Any]:
    source_edges = graph.edge_index
    source_scores = graph.edge_score
    degrees_source = _degrees(source_edges, graph.node_count)
    degrees_result = _degrees(edges, graph.node_count)
    sorted_source = np.sort(source_scores)
    sorted_result = np.sort(scores)
    weight_multiset_equal = bool(
        sorted_source.shape == sorted_result.shape
        and np.array_equal(sorted_source, sorted_result)
    )
    strength_source = _strength(source_edges, source_scores, graph.node_count)
    strength_result = _strength(edges, scores, graph.node_count)
    delta = strength_result - strength_source
    passed = bool(
        successes == success_target
        and attempts <= attempt_limit
        and np.array_equal(degrees_source, degrees_result)
        and weight_multiset_equal
        and not np.array_equal(edges, source_edges)
        and t009_array_sha256(edges) != t009_array_sha256(source_edges)
    )
    audit: Dict[str, Any] = {
        "kind": "t010-skill-shuffle-audit",
        "status": "pass" if passed else "fail",
        "algorithm": SHUFFLE_ALGORITHM,
        "algorithm_version": SHUFFLE_ALGORITHM_VERSION,
        "seed": int(seed),
        "numpy_version": np.__version__,
        "rng": "numpy.random.Generator(numpy.random.PCG64(seed))",
        "rng_call_protocol": (
            "each attempt: rng.integers(0,E) first slot, rng.integers(0,E-1) "
            "mapped to a distinct second slot; when four endpoints are distinct, "
            "rng.integers(0,2) picks one cross-reconnection; after the loop "
            "rng.permutation(E) assigns original float64 weights to sorted edges"
        ),
        "source_edge_count": int(graph.edge_count),
        "success_target": int(success_target),
        "attempt_limit": int(attempt_limit),
        "successes": int(successes),
        "attempts": int(attempts),
        "rejected_no_four_distinct_endpoints": int(rejected_no_endpoints),
        "rejected_duplicate_or_self": int(rejected_duplicate),
        "degrees_equal": bool(np.array_equal(degrees_source, degrees_result)),
        "degree_sha256": t009_array_sha256(degrees_result),
        "weight_multiset_equal": weight_multiset_equal,
        "weights_total": float(np.sum(source_scores)),
        "weights_multiset_sha256": t009_array_sha256(sorted_result),
        "distinct_from_source": bool(not np.array_equal(edges, source_edges)),
        "edge_index_sha256": t009_array_sha256(edges),
        "edge_score_sha256": t009_array_sha256(scores),
        "source_edge_index_sha256": t009_array_sha256(source_edges),
        "source_edge_score_sha256": t009_array_sha256(source_scores),
        "permutation_sha256": permutation_digest,
        "strength": {
            "source_total": float(np.sum(strength_source)),
            "shuffled_total": float(np.sum(strength_result)),
            "changed_nodes": int(np.count_nonzero(delta != 0.0)),
            "max_abs_change": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "source_sha256": t009_array_sha256(strength_source),
            "shuffled_sha256": t009_array_sha256(strength_result),
            "delta_sha256": t009_array_sha256(delta),
        },
        "overlap_with_source": edge_overlap(source_edges, edges),
        "invariants": {
            "degree_preserved": bool(np.array_equal(degrees_source, degrees_result)),
            "weight_multiset_equal": weight_multiset_equal,
            "edge_set_changed": bool(not np.array_equal(edges, source_edges)),
            "success_target_attained": bool(successes == success_target),
        },
    }
    audit["audit_id"] = protocol.content_sha256(audit)
    return audit


def shuffle_skill_graph(
    graph: SkillGraph,
    seed: int,
    *,
    audit_path: Optional[Path] = None,
) -> ShuffledSkillGraph:
    """One PCG64(seed) skill-level slot swap followed by one weight permutation."""
    if seed not in protocol.SHUFFLE_SEEDS:
        raise GraphShuffleError(
            f"graph seed {seed!r} is outside {list(protocol.SHUFFLE_SEEDS)}"
        )
    edges = np.ascontiguousarray(np.asarray(graph.edge_index, dtype=np.int64))
    scores = np.ascontiguousarray(np.asarray(graph.edge_score, dtype=np.float64))
    nodes = int(graph.skills.shape[0])
    edge_count = int(edges.shape[0])
    success_target = SHUFFLE_SUCCESS_FACTOR * edge_count
    attempt_limit = SHUFFLE_ATTEMPT_FACTOR * edge_count
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    current = edges.copy()
    edge_set = _edge_set(current)
    successes = 0
    attempts = 0
    rejected_no_endpoints = 0
    rejected_duplicate = 0
    if edge_count < 2:
        audit = _shuffle_audit(
            graph,
            seed,
            current,
            scores,
            successes=0,
            attempts=0,
            rejected_no_endpoints=0,
            rejected_duplicate=0,
            success_target=success_target,
            attempt_limit=attempt_limit,
            permutation_digest="not-drawn",
        )
        audit["status"] = "fail"
        audit["failure_reason"] = "at least two edge slots are required for an exchange"
        audit["audit_id"] = protocol.content_sha256(
            {k: v for k, v in audit.items() if k != "audit_id"}
        )
        if audit_path is not None:
            artifacts.atomic_write_json(Path(audit_path), audit)
        raise GraphShuffleError(
            f"graph seed {seed}: {audit['failure_reason']}", audit
        )
    while successes < success_target and attempts < attempt_limit:
        attempts += 1
        first = int(rng.integers(0, edge_count))
        raw_second = int(rng.integers(0, edge_count - 1))
        second = raw_second if raw_second < first else raw_second + 1
        a, b = (int(v) for v in current[first])
        c, d = (int(v) for v in current[second])
        if len({a, b, c, d}) < 4:
            rejected_no_endpoints += 1
            continue
        choice = int(rng.integers(0, 2))
        if choice == 0:
            first_new = (a, c) if a < c else (c, a)
            second_new = (b, d) if b < d else (d, b)
        else:
            first_new = (a, d) if a < d else (d, a)
            second_new = (b, c) if b < c else (c, b)
        if first_new[0] == first_new[1] or second_new[0] == second_new[1]:
            rejected_duplicate += 1
            continue
        if first_new == second_new or first_new in edge_set or second_new in edge_set:
            rejected_duplicate += 1
            continue
        # The two proposals were built from two current distinct edges whose
        # slots are removed before the proposed replacements are inserted.
        edge_set.remove((a, b))
        edge_set.remove((c, d))
        edge_set.add(first_new)
        edge_set.add(second_new)
        current[first] = first_new
        current[second] = second_new
        successes += 1
    order = np.lexsort((current[:, 1], current[:, 0]))
    sorted_edges = np.ascontiguousarray(current[order], dtype=np.int64)
    permutation = rng.permutation(edge_count)
    shuffled_scores = np.ascontiguousarray(scores[permutation], dtype=np.float64)
    audit = _shuffle_audit(
        graph,
        seed,
        sorted_edges,
        shuffled_scores,
        successes=successes,
        attempts=attempts,
        rejected_no_endpoints=rejected_no_endpoints,
        rejected_duplicate=rejected_duplicate,
        success_target=success_target,
        attempt_limit=attempt_limit,
        permutation_digest=t009_array_sha256(np.asarray(permutation, dtype=np.int64)),
    )
    if audit["status"] != "pass":
        audit["failure_reason"] = (
            "exchange success target not reached"
            if successes != success_target
            else "a graph invariant differs"
        )
        audit["audit_id"] = protocol.content_sha256(
            {k: v for k, v in audit.items() if k != "audit_id"}
        )
        if audit_path is not None:
            artifacts.atomic_write_json(Path(audit_path), audit)
        raise GraphShuffleError(
            f"graph seed {seed}: {audit['failure_reason']} "
            f"(successes {successes}/{success_target}, attempts {attempts}/{attempt_limit})",
            audit,
        )
    if audit_path is not None:
        artifacts.atomic_write_json(Path(audit_path), audit)
    return ShuffledSkillGraph(
        skills=graph.skills,
        edge_index=sorted_edges,
        edge_score=shuffled_scores,
        seed=int(seed),
        audit=audit,
        strength_source=_strength(graph.edge_index, graph.edge_score, nodes),
        strength_shuffled=_strength(sorted_edges, shuffled_scores, nodes),
    )


def _control_set_audit(
    source: SkillGraph,
    controls: Sequence[ShuffledSkillGraph],
) -> Dict[str, Any]:
    named = [("cosine", source.edge_index)] + [
        (control.label, control.edge_index) for control in controls
    ]
    pairs: Dict[str, Any] = {}
    for (left_name, left), (right_name, right) in itertools.combinations(named, 2):
        pairs[f"{left_name}|{right_name}"] = edge_overlap(left, right)
    distinct = len({t009_array_sha256(edges) for _, edges in named}) == len(named)
    all_pass = all(control.audit.get("status") == "pass" for control in controls) and distinct
    audit = {
        "kind": "t010-control-set-audit",
        "status": "pass" if all_pass else "fail",
        "algorithm": SHUFFLE_ALGORITHM,
        "algorithm_version": SHUFFLE_ALGORITHM_VERSION,
        "seeds": [int(control.seed) for control in controls],
        "four_edge_sets_distinct": bool(distinct),
        "pairwise_overlap": pairs,
        "pair_count": len(pairs),
        "denominator_note": "each pair reports intersection, overlap_fraction_of_left, overlap_fraction_of_right and jaccard; all left/right edge counts are equal E",
        "control_audits": [control.audit for control in controls],
        "source_edge_index_sha256": t009_array_sha256(source.edge_index),
        "source_edge_score_sha256": t009_array_sha256(source.edge_score),
    }
    audit["audit_id"] = protocol.content_sha256(
        {k: v for k, v in audit.items() if k != "audit_id"}
    )
    return audit


def validate_control_set(
    source: SkillGraph,
    controls: Sequence[ShuffledSkillGraph],
    *,
    audit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify all four edge sets are distinct and the generated audit passes."""
    problems: List[str] = []
    if [int(control.seed) for control in controls] != list(protocol.SHUFFLE_SEEDS):
        problems.append("controls must be seed 0,1,2 in order")
    for control in controls:
        if control.audit.get("status") != "pass":
            problems.append(f"control {control.seed} audit did not pass")
        if control.edge_index.shape != source.edge_index.shape:
            problems.append(f"control {control.seed} edge count differs")
        if not np.array_equal(
            _degrees(source.edge_index, source.node_count),
            _degrees(control.edge_index, control.node_count),
        ):
            problems.append(f"control {control.seed} changed node degrees")
        if not np.array_equal(np.sort(source.edge_score), np.sort(control.edge_score)):
            problems.append(f"control {control.seed} changed the float64 weight multiset")
        if t009_array_sha256(control.edge_index) != control.audit.get("edge_index_sha256"):
            problems.append(f"control {control.seed} edge digest differs from its audit")
        if t009_array_sha256(control.edge_score) != control.audit.get("edge_score_sha256"):
            problems.append(f"control {control.seed} score digest differs from its audit")
    audit = _control_set_audit(source, controls)
    if not audit["four_edge_sets_distinct"]:
        problems.append("the source and shuffled edge sets are not all pairwise distinct")
    audit["problems"] = problems
    if problems:
        audit["status"] = "fail"
        audit["audit_id"] = protocol.content_sha256(
            {k: v for k, v in audit.items() if k != "audit_id"}
        )
    if audit_path is not None:
        artifacts.atomic_write_json(Path(audit_path), audit)
    if problems:
        raise ControlSetError("; ".join(problems), audit)
    return audit


def _control_cache_paths(cache_dir: Path, seed: int) -> Tuple[Path, Path]:
    return (
        cache_dir / f"shuffled-g{seed}.npz",
        cache_dir / f"shuffled-g{seed}.json",
    )


def _load_cached_control(
    source: SkillGraph,
    cache_dir: Path,
    seed: int,
) -> Optional[ShuffledSkillGraph]:
    array_path, audit_path = _control_cache_paths(cache_dir, seed)
    if not array_path.exists() and not audit_path.exists():
        return None
    if not array_path.is_file() or not audit_path.is_file():
        raise ControlSetError(
            f"partial shuffle cache for seed {seed}: both {array_path.name} and "
            f"{audit_path.name} are required"
        )
    audit = artifacts.read_json(audit_path)
    if audit.get("kind") != "t010-skill-shuffle-audit" or audit.get("status") != "pass":
        raise ControlSetError(f"cached shuffle audit for seed {seed} is not a pass")
    if audit.get("seed") != seed:
        raise ControlSetError(f"cached shuffle audit seed differs for seed {seed}")
    if audit.get("source_edge_index_sha256") != t009_array_sha256(source.edge_index):
        raise ControlSetError(f"cached shuffle source edge digest differs for seed {seed}")
    if audit.get("source_edge_score_sha256") != t009_array_sha256(source.edge_score):
        raise ControlSetError(f"cached shuffle source weight digest differs for seed {seed}")
    try:
        with np.load(array_path, allow_pickle=False) as bundle:
            files = set(bundle.files)
            required = {"edge_index", "edge_score", "strength_source", "strength_shuffled"}
            if not required.issubset(files):
                raise ValueError(f"missing arrays {sorted(required - files)}")
            edges = np.asarray(bundle["edge_index"], dtype=np.int64)
            scores = np.asarray(bundle["edge_score"], dtype=np.float64)
            strength_source = np.asarray(bundle["strength_source"], dtype=np.float64)
            strength_shuffled = np.asarray(bundle["strength_shuffled"], dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise ControlSetError(f"cannot read cached shuffle for seed {seed}: {exc}") from exc
    if t009_array_sha256(edges) != audit.get("edge_index_sha256"):
        raise ControlSetError(f"cached shuffle edge digest differs for seed {seed}")
    if t009_array_sha256(scores) != audit.get("edge_score_sha256"):
        raise ControlSetError(f"cached shuffle weight digest differs for seed {seed}")
    if edges.dtype != np.int64 or edges.shape != source.edge_index.shape:
        raise ControlSetError(f"cached shuffle edge shape differs for seed {seed}")
    if not np.array_equal(_degrees(edges, source.node_count), _degrees(source.edge_index, source.node_count)):
        raise ControlSetError(f"cached shuffle changed degrees for seed {seed}")
    if not np.array_equal(np.sort(scores), np.sort(source.edge_score)):
        raise ControlSetError(f"cached shuffle changed weight multiset for seed {seed}")
    return ShuffledSkillGraph(
        skills=source.skills,
        edge_index=np.ascontiguousarray(edges),
        edge_score=np.ascontiguousarray(scores),
        seed=int(seed),
        audit=audit,
        strength_source=strength_source,
        strength_shuffled=strength_shuffled,
    )


def build_control_set(
    source: SkillGraph,
    *,
    cache_dir: Optional[Path] = None,
    audit_path: Optional[Path] = None,
) -> ControlSet:
    """Build once and reuse three skill-level controls for seeds 0,1,2.

    With ``cache_dir`` an existing complete cache is loaded and validated; a
    partial cache is refused rather than silently regenerated.  Repeating the
    call therefore does not change any cache bytes.
    """
    controls: List[ShuffledSkillGraph] = []
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        existing = [_load_cached_control(source, cache_dir, seed) for seed in protocol.SHUFFLE_SEEDS]
        if all(item is None for item in existing):
            pass
        elif any(item is None for item in existing):
            raise ControlSetError(
                "partial control cache: all three seed files must be present; "
                "existing controls will not be regenerated"
            )
        else:
            controls = [item for item in existing if item is not None]
    if not controls:
        controls = []
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        for seed in protocol.SHUFFLE_SEEDS:
            audit_file = _control_cache_paths(cache_dir, seed)[1] if cache_dir is not None else None
            if cache_dir is None and audit_path is not None:
                audit_file = Path(audit_path).with_name(f"shuffled-g{seed}.json")
            control = shuffle_skill_graph(source, seed, audit_path=audit_file)
            if cache_dir is not None:
                array_path = _control_cache_paths(cache_dir, seed)[0]
                artifacts.atomic_write_npz(
                    array_path,
                    {
                        "edge_index": control.edge_index,
                        "edge_score": control.edge_score,
                        "strength_source": control.strength_source,
                        "strength_shuffled": control.strength_shuffled,
                    },
                )
            controls.append(control)
    if len(controls) != 3:
        raise ControlSetError("T010 requires exactly three control graphs")
    audit = validate_control_set(source, controls, audit_path=audit_path)
    control_set = ControlSet(source=source, controls=tuple(controls), audit=audit)
    if cache_dir is not None:
        manifest_path = Path(cache_dir) / "controls-manifest.json"
        if not manifest_path.is_file():
            entries = {}
            for seed in protocol.SHUFFLE_SEEDS:
                array_path, audit_file = _control_cache_paths(cache_dir, seed)
                entries[array_path.name] = protocol.sha256_file(array_path)
                entries[audit_file.name] = protocol.sha256_file(audit_file)
            entries["control-set-audit.json"] = protocol.content_sha256(audit)
            artifacts.atomic_write_json(
                manifest_path,
                {
                    "kind": "t010-controls-manifest",
                    "scientific_version": protocol.SCIENTIFIC_VERSION,
                    "algorithm": SHUFFLE_ALGORITHM,
                    "algorithm_version": SHUFFLE_ALGORITHM_VERSION,
                    "source_edge_index_sha256": t009_array_sha256(source.edge_index),
                    "source_edge_score_sha256": t009_array_sha256(source.edge_score),
                    "same_control_reused_across_model_seeds_alpha_repeat": True,
                    "files": entries,
                    "control_set_audit_id": audit["audit_id"],
                },
            )
            artifacts.atomic_write_json(cache_dir / "control-set-audit.json", audit)
    return control_set


# ---------------------------------------------------------------------------
# weighted destination-normalized index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightedNeighborIndex:
    node_keys: np.ndarray
    target: np.ndarray
    source: np.ndarray
    raw_weight: np.ndarray
    coefficient_unrounded: np.ndarray
    coefficient: np.ndarray
    destination_weight_sum: np.ndarray
    coverage: np.ndarray
    contexts: np.ndarray
    identity: Dict[str, Any]

    @property
    def node_count(self) -> int:
        return int(self.node_keys.shape[0])

    @property
    def directed_edge_count(self) -> int:
        return int(self.target.shape[0])

    @property
    def context_count(self) -> int:
        return int(self.contexts.shape[0])

    @property
    def skills_per_context(self) -> int:
        return int(self.node_count // max(1, self.context_count))

    def identity_id(self) -> str:
        return protocol.content_sha256(self.identity)

    def as_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "node_keys": self.node_keys,
            "target": self.target,
            "source": self.source,
            "raw_weight": self.raw_weight,
            "coefficient_unrounded": self.coefficient_unrounded,
            "coefficient": self.coefficient,
            "destination_weight_sum": self.destination_weight_sum,
            "coverage": self.coverage,
            "contexts": self.contexts,
        }


def _weighted_identity(
    *,
    graph_identity_id: str,
    node_keys: np.ndarray,
    target: np.ndarray,
    source: np.ndarray,
    raw_weight: np.ndarray,
    coefficient_unrounded: np.ndarray,
    coefficient: np.ndarray,
    destination_weight_sum: np.ndarray,
    coverage: np.ndarray,
    contexts: np.ndarray,
) -> Dict[str, Any]:
    payload = {
        "kind": "t010-weighted-neighbor-index",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "graph_identity_id": graph_identity_id,
        "node_keys_sha256": t009_canonical_key_sha256(node_keys),
        "nodes": int(node_keys.shape[0]),
        "contexts": [int(value) for value in contexts.tolist()],
        "skills_per_context": int(node_keys.shape[0] // max(1, contexts.shape[0])),
        "directed_edges": int(target.shape[0]),
        "order": "stable ascending (target, source) canonical node indices",
        "normalization": "sum raw float64 weights per destination; divide in float64; cast only the stored execution coefficient to FP32",
        "raw_weight_sha256": t009_array_sha256(raw_weight),
        "coefficient_unrounded_sha256": t009_array_sha256(coefficient_unrounded),
        "coefficient_fp32_sha256": t009_array_sha256(coefficient),
        "destination_weight_sum_sha256": t009_array_sha256(destination_weight_sum),
        "coverage_sha256": t009_array_sha256(coverage),
        "target_sha256": t009_array_sha256(target),
        "source_sha256": t009_array_sha256(source),
        "node_key_sha256": t009_array_sha256(node_keys),
    }
    payload["identity_id"] = protocol.content_sha256(payload)
    return payload


def build_weighted_index(
    graph: Any,
    *,
    target_keys: Optional[np.ndarray] = None,
    target_contexts: Optional[np.ndarray] = None,
) -> WeightedNeighborIndex:
    """Expand one skill graph to every context and normalize per destination."""
    skills = np.asarray(graph.skills, dtype=np.int64)
    edges = np.asarray(graph.edge_index, dtype=np.int64)
    scores = np.asarray(graph.edge_score, dtype=np.float64)
    if target_keys is None:
        if isinstance(graph, FrozenGraph):
            target_keys = graph.target_keys
        else:
            raise GraphError("target_keys are required for a standalone skill graph")
    keys = np.asarray(target_keys, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] != 2:
        raise GraphError("target_keys must be [N, 2]")
    contexts_unique, target_skill_ids, canonical = validate_canonical_grid(
        keys, ("r0_id", "skill_id")
    )
    if not np.array_equal(target_skill_ids, skills):
        missing = np.setdiff1d(skills, target_skill_ids)
        extra = np.setdiff1d(target_skill_ids, skills)
        raise GraphError(
            "target skill set differs from the graph skill set; "
            f"missing={missing[:5].tolist()} extra={extra[:5].tolist()}"
        )
    if target_contexts is not None and not np.array_equal(
        np.asarray(target_contexts, dtype=np.int64), contexts_unique
    ):
        raise GraphError("explicit target contexts differ from the canonical keys")
    contexts = contexts_unique
    context_count = int(contexts.shape[0])
    skill_count = int(skills.shape[0])
    node_count = int(keys.shape[0])
    if node_count != context_count * skill_count:
        raise GraphError("canonical node count is not contexts x skills")

    if edges.shape[0] == 0:
        target = np.empty(0, dtype=np.int64)
        source = np.empty(0, dtype=np.int64)
        raw = np.empty(0, dtype=np.float64)
    else:
        # Source skill positions are identical to the target skill positions
        # because the target skills are required to equal the source table.
        left = np.tile(edges[:, 0], context_count)
        right = np.tile(edges[:, 1], context_count)
        offsets = np.repeat(
            np.arange(context_count, dtype=np.int64) * skill_count,
            edges.shape[0],
        )
        target = np.concatenate([right + offsets, left + offsets]).astype(np.int64)
        source = np.concatenate([left + offsets, right + offsets]).astype(np.int64)
        raw = np.tile(np.concatenate([scores, scores]), context_count).astype(np.float64)
        order = np.lexsort((source, target))
        target = np.ascontiguousarray(target[order])
        source = np.ascontiguousarray(source[order])
        raw = np.ascontiguousarray(raw[order])
    if target.size and np.any(target // skill_count != source // skill_count):
        raise GraphError("weighted index has a cross-context edge")
    if target.size and np.unique(np.stack([target, source], axis=1), axis=0).shape[0] != target.size:
        raise GraphError("weighted index contains duplicate directed edges")
    destination_sum = np.bincount(
        target, weights=raw, minlength=node_count
    ).astype(np.float64)
    coverage = destination_sum > 0.0
    coefficient_unrounded = np.zeros_like(raw, dtype=np.float64)
    if raw.size:
        coefficient_unrounded = raw / destination_sum[target]
    coefficient = np.ascontiguousarray(coefficient_unrounded.astype(np.float32))
    if raw.size and not np.isfinite(coefficient).all():
        raise GraphError("weighted index coefficients contain nonfinite values")
    # The same per-context edge structure must be repeated exactly.  The
    # source and target arrays are already sorted globally by target and source,
    # hence each context occupies one contiguous block of the same length.
    per_context_directed = int(target.size // context_count)
    if target.size % context_count != 0:
        raise GraphError("weighted index cannot be divided into equal context blocks")
    block_id = target // skill_count
    if target.size:
        expected_blocks = np.repeat(np.arange(context_count), per_context_directed)
        if not np.array_equal(block_id, expected_blocks):
            raise GraphError("weighted index contexts are not contiguous canonical blocks")
        block_target = target[:per_context_directed] % skill_count
        block_source = source[:per_context_directed] % skill_count
        for context_index in range(1, context_count):
            start = context_index * per_context_directed
            if not np.array_equal(target[start : start + per_context_directed] % skill_count, block_target):
                raise GraphError(f"weighted index context {context_index} topology differs")
            if not np.array_equal(source[start : start + per_context_directed] % skill_count, block_source):
                raise GraphError(f"weighted index context {context_index} source topology differs")
    coverage_matrix = coverage.reshape(context_count, skill_count)
    if not np.all(coverage_matrix == coverage_matrix[0]):
        raise GraphError("coverage differs across contexts for the same skill graph")
    # Record the per-context semantic fingerprint in the identity, not just the
    # full-array digest, so a future verifier can compare one context directly.
    block_identity = t009_array_sha256(
        np.stack([block_target if target.size else np.empty(0, dtype=np.int64),
                  block_source if target.size else np.empty(0, dtype=np.int64)], axis=1)
    ) if target.size else t009_array_sha256(np.empty((0, 2), dtype=np.int64))
    if callable(getattr(graph, "identity_id", None)):
        graph_identity_id = graph.identity_id()
    elif isinstance(getattr(graph, "identity_id", None), str):
        graph_identity_id = graph.identity_id
    else:
        graph_identity_id = protocol.content_sha256(graph.identity_payload())
    identity = _weighted_identity(
        graph_identity_id=graph_identity_id,
        node_keys=keys,
        target=target,
        source=source,
        raw_weight=raw,
        coefficient_unrounded=coefficient_unrounded,
        coefficient=coefficient,
        destination_weight_sum=destination_sum,
        coverage=coverage,
        contexts=contexts,
    )
    identity["per_context_pair_sha256"] = block_identity
    identity["per_context_node_coverage_sha256"] = t009_array_sha256(coverage_matrix[0])
    identity["contexts_identical"] = True
    identity["no_cross_context_edges"] = True
    identity["all_nodes_retained"] = True
    identity["node_count_is_contexts_times_skills"] = True
    # Content identity excludes the repeated per-context full-array fields only
    # in the sense that the identity_id is the digest of all fields recorded.
    identity["identity_id"] = protocol.content_sha256(
        {k: v for k, v in identity.items() if k != "identity_id"}
    )
    return WeightedNeighborIndex(
        node_keys=np.ascontiguousarray(keys, dtype=np.int64),
        target=np.ascontiguousarray(target, dtype=np.int64),
        source=np.ascontiguousarray(source, dtype=np.int64),
        raw_weight=np.ascontiguousarray(raw, dtype=np.float64),
        coefficient_unrounded=np.ascontiguousarray(coefficient_unrounded, dtype=np.float64),
        coefficient=np.ascontiguousarray(coefficient, dtype=np.float32),
        destination_weight_sum=np.ascontiguousarray(destination_sum, dtype=np.float64),
        coverage=np.ascontiguousarray(coverage, dtype=np.bool_),
        contexts=np.ascontiguousarray(contexts, dtype=np.int64),
        identity=identity,
    )


def build_weighted_indexes(frozen: FrozenGraph, control_set: ControlSet) -> Dict[str, WeightedNeighborIndex]:
    indexes = {
        "cosine": build_weighted_index(frozen.source, target_keys=frozen.target_keys),
    }
    for control in control_set.controls:
        indexes[control.label] = build_weighted_index(control, target_keys=frozen.target_keys)
    return indexes


def save_weighted_index(path: Path, index: WeightedNeighborIndex) -> Dict[str, Any]:
    path = Path(path)
    arrays = index.as_arrays()
    artifacts.atomic_write_npz(path, arrays)
    sidecar = path.with_suffix(".json")
    payload = {
        "kind": "t010-weighted-index-cache",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "identity": index.identity,
        "array_file_sha256": protocol.sha256_file(path),
        "arrays": {
            name: {"dtype": str(value.dtype), "shape": list(value.shape)}
            for name, value in arrays.items()
        },
    }
    artifacts.atomic_write_json(sidecar, payload)
    return payload


def _identity_from_arrays(
    *,
    graph_identity_id: str,
    node_keys: np.ndarray,
    target: np.ndarray,
    source: np.ndarray,
    raw_weight: np.ndarray,
    coefficient_unrounded: np.ndarray,
    coefficient: np.ndarray,
    destination_weight_sum: np.ndarray,
    coverage: np.ndarray,
    contexts: np.ndarray,
) -> Dict[str, Any]:
    return _weighted_identity(
        graph_identity_id=graph_identity_id,
        node_keys=node_keys,
        target=target,
        source=source,
        raw_weight=raw_weight,
        coefficient_unrounded=coefficient_unrounded,
        coefficient=coefficient,
        destination_weight_sum=destination_weight_sum,
        coverage=coverage,
        contexts=contexts,
    )


def read_weighted_index(
    path: Path,
    *,
    expected_identity_id: Optional[str] = None,
) -> WeightedNeighborIndex:
    path = Path(path)
    sidecar = path.with_suffix(".json")
    payload = artifacts.read_json(sidecar)
    if payload.get("kind") != "t010-weighted-index-cache":
        raise GraphError(f"{sidecar} is not a weighted index cache")
    expected_file_sha = payload.get("array_file_sha256")
    actual_file_sha = protocol.sha256_file(path)
    if actual_file_sha != expected_file_sha:
        raise GraphError("weighted index array file digest differs from its sidecar")
    identity = dict(payload.get("identity") or {})
    identity_id = identity.pop("identity_id", None)
    if identity_id != protocol.content_sha256(identity):
        raise GraphError("weighted index identity_id differs from its payload")
    try:
        with np.load(path, allow_pickle=False) as bundle:
            required = {
                "node_keys",
                "target",
                "source",
                "raw_weight",
                "coefficient_unrounded",
                "coefficient",
                "destination_weight_sum",
                "coverage",
                "contexts",
            }
            missing = sorted(required - set(bundle.files))
            if missing:
                raise GraphError(f"weighted index is missing arrays {missing}")
            arrays = {name: np.asarray(bundle[name]) for name in required}
    except (OSError, ValueError) as exc:
        raise GraphError(f"cannot read weighted index {path}: {exc}") from exc
    recomputed = _identity_from_arrays(
        graph_identity_id=str(identity.get("graph_identity_id")),
        node_keys=arrays["node_keys"],
        target=arrays["target"],
        source=arrays["source"],
        raw_weight=arrays["raw_weight"],
        coefficient_unrounded=arrays["coefficient_unrounded"],
        coefficient=arrays["coefficient"],
        destination_weight_sum=arrays["destination_weight_sum"],
        coverage=arrays["coverage"],
        contexts=arrays["contexts"],
    )
    for key in (
        "node_keys_sha256",
        "raw_weight_sha256",
        "coefficient_unrounded_sha256",
        "coefficient_fp32_sha256",
        "destination_weight_sum_sha256",
        "coverage_sha256",
        "target_sha256",
        "source_sha256",
        "node_key_sha256",
    ):
        if recomputed.get(key) != identity.get(key):
            raise GraphError(f"weighted index cached identity differs at {key}")
    if expected_identity_id is not None and identity_id != expected_identity_id:
        raise GraphError("weighted index identity differs from the expected graph identity")
    # The cached array shapes, canonical sort and per-context repetition are
    # also part of the index contract, not just opaque byte digests.
    expected_dtypes = {
        "node_keys": np.int64,
        "target": np.int64,
        "source": np.int64,
        "raw_weight": np.float64,
        "coefficient_unrounded": np.float64,
        "coefficient": np.float32,
        "destination_weight_sum": np.float64,
        "coverage": np.bool_,
        "contexts": np.int64,
    }
    for name, dtype in expected_dtypes.items():
        if arrays[name].dtype != np.dtype(dtype):
            raise GraphError(f"weighted index cached array {name} has dtype {arrays[name].dtype}")
    node_keys = arrays["node_keys"]
    target = arrays["target"]
    source = arrays["source"]
    raw_weight = arrays["raw_weight"]
    contexts = arrays["contexts"]
    nodes = int(node_keys.shape[0])
    context_count = int(contexts.shape[0])
    if node_keys.ndim != 2 or node_keys.shape[1] != 2 or node_keys.shape[0] != nodes:
        raise GraphError("weighted index cached node_keys have an invalid shape")
    if context_count <= 0 or nodes % context_count != 0:
        raise GraphError("weighted index cached context/node count is inconsistent")
    skill_count = nodes // context_count
    if target.shape != source.shape or raw_weight.shape != target.shape:
        raise GraphError("weighted index cached edge arrays differ in shape")
    if arrays["coefficient"].shape != target.shape or arrays["coefficient_unrounded"].shape != target.shape:
        raise GraphError("weighted index cached coefficient arrays differ in shape")
    if arrays["destination_weight_sum"].shape != (nodes,) or arrays["coverage"].shape != (nodes,):
        raise GraphError("weighted index cached destination arrays differ in shape")
    if target.size:
        order = np.lexsort((source, target))
        if not np.array_equal(order, np.arange(target.size)):
            raise GraphError("weighted index cached edges are not sorted by (target, source)")
        if np.any(target // skill_count != source // skill_count):
            raise GraphError("weighted index cached edges cross a context")
        if np.unique(np.stack([target, source], axis=1), axis=0).shape[0] != target.size:
            raise GraphError("weighted index cached directed edges are duplicated")
    sums = np.bincount(target, weights=raw_weight, minlength=nodes).astype(np.float64)
    if not np.array_equal(sums, arrays["destination_weight_sum"]):
        raise GraphError("weighted index cached destination weight sums differ from the raw edges")
    if not np.array_equal(arrays["coverage"], sums > 0):
        raise GraphError("weighted index cached coverage differs from the weighted destinations")
    expected_unrounded = raw_weight / sums[target] if target.size else raw_weight.copy()
    if not np.array_equal(expected_unrounded, arrays["coefficient_unrounded"]):
        raise GraphError("weighted index cached unrounded coefficients differ from float64 normalization")
    if not np.array_equal(arrays["coefficient"], expected_unrounded.astype(np.float32)):
        raise GraphError("weighted index cached FP32 coefficients differ from the float64 values")
    if target.size:
        per_context = int(target.size // context_count)
        if target.size % context_count != 0:
            raise GraphError("weighted index cached edges cannot be divided into equal contexts")
        block_target = target[:per_context] % skill_count
        block_source = source[:per_context] % skill_count
        for context_index in range(1, context_count):
            start = context_index * per_context
            if not np.array_equal(target[start:start + per_context] % skill_count, block_target):
                raise GraphError(f"weighted index cached context {context_index} topology differs")
            if not np.array_equal(source[start:start + per_context] % skill_count, block_source):
                raise GraphError(f"weighted index cached context {context_index} source topology differs")
    else:
        block_target = np.empty(0, dtype=np.int64)
        block_source = np.empty(0, dtype=np.int64)
    coverage_matrix = arrays["coverage"].reshape(context_count, skill_count)
    if not np.all(coverage_matrix == coverage_matrix[0]):
        raise GraphError("weighted index cached coverage differs across contexts")
    pair_sha = t009_array_sha256(
        np.stack([block_target, block_source], axis=1).astype(np.int64)
    ) if target.size else t009_array_sha256(np.empty((0, 2), dtype=np.int64))
    if identity.get("per_context_pair_sha256") != pair_sha:
        raise GraphError("weighted index cached per-context pair digest differs")
    coverage_row_sha = t009_array_sha256(
        arrays["coverage"].reshape(context_count, skill_count)[0]
    )
    if identity.get("per_context_node_coverage_sha256") != coverage_row_sha:
        raise GraphError("weighted index cached per-context coverage digest differs")
    if identity.get("nodes") != nodes or identity.get("contexts") != [int(v) for v in contexts.tolist()]:
        raise GraphError("weighted index cached node/context identity differs")
    if identity.get("directed_edges") != int(target.size):
        raise GraphError("weighted index cached directed-edge count differs")
    identity["identity_id"] = identity_id
    return WeightedNeighborIndex(
        node_keys=arrays["node_keys"],
        target=arrays["target"],
        source=arrays["source"],
        raw_weight=arrays["raw_weight"],
        coefficient_unrounded=arrays["coefficient_unrounded"],
        coefficient=arrays["coefficient"],
        destination_weight_sum=arrays["destination_weight_sum"],
        coverage=arrays["coverage"],
        contexts=arrays["contexts"],
        identity=identity,
    )


def prepare_graph_cache(frozen: FrozenGraph, cache_dir: Path) -> Dict[str, Any]:
    """Prepare/reuse the three controls once and cache each weighted index."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    control_dir = cache_dir / "controls"
    control_set = build_control_set(frozen.source, cache_dir=control_dir)
    index_dir = cache_dir / "indexes"
    index_dir.mkdir(parents=True, exist_ok=True)
    indexes: Dict[str, WeightedNeighborIndex] = {}
    for name, graph in [("cosine", frozen.source)] + [
        (control.label, control) for control in control_set.controls
    ]:
        path = index_dir / f"{name}.npz"
        sidecar = path.with_suffix(".json")
        if path.is_file() and sidecar.is_file():
            indexes[name] = read_weighted_index(path)
            expected = build_weighted_index(graph, target_keys=frozen.target_keys).identity_id()
            if indexes[name].identity_id() != expected:
                raise GraphError(
                    f"cached weighted index {name} identity differs from current graph inputs"
                )
        elif path.exists() or sidecar.exists():
            raise GraphError(
                f"partial weighted index cache for {name}: both array and sidecar are required"
            )
        else:
            index = build_weighted_index(graph, target_keys=frozen.target_keys)
            save_weighted_index(path, index)
            indexes[name] = index
    summary = {
        "kind": "t010-graph-cache",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "source_identity": frozen.identity,
        "source_identity_id": frozen.identity_id(),
        "control_audit": control_set.audit,
        "indexes": {
            name: {
                "identity_id": index.identity_id(),
                "nodes": index.node_count,
                "directed_edges": index.directed_edge_count,
                "contexts": index.context_count,
            }
            for name, index in indexes.items()
        },
        "three_controls_generated_once": True,
        "controls_reused_across_model_seeds_alpha_repeat": True,
    }
    artifacts.atomic_write_json(cache_dir / "graph-cache.json", summary)
    return summary
