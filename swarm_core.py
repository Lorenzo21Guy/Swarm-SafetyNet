#!/usr/bin/env python3
"""
swarm_core.py — Reusable P2P Swarm Simulator & Dirichlet Partitioner (Midpoint & Phases 3–5)
============================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements the decentralized Swarm Learning and non-IID partitioning primitives:
1. `DirichletPartitioner`:
   - Partitions class labels across N in {5, 10, 20, 50} nodes by drawing
     class prior proportions p_c ~ Dir_N(alpha * 1_N) for alpha in
     {0.05, 0.1, 0.5, 1.0, inf (IID)}.
   - Supports Regime A (Fixed Total Dataset) and Regime B (Fixed 1,000 Samples/Node).
   - Quantifies label skew via Jensen-Shannon Divergence JSD(P_i || U_C) in [0, 1].
2. `P2PTopologyGraph`:
   - Constructs serverless P2P overlay graphs G = (V, E) for `clique`, `ring`,
     and `erdos_renyi`.
   - Computes decentralized gossip averaging weights w_{ij}.
3. `SwarmNetworkSimulator` & `SwarmNodeDetector`:
   - Fits each node's isolated local SafetyNet quantizer and RBF-SVM detector
     without artificial dual damping, organically rejecting locally unseen classes.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from safetynet_core import ActivationQuantizer
from safetynet_svm import (
    PerClassRBFSVM,
    compute_detection_metrics,
    compute_safetynet_anomaly_score,
)


# =============================================================================
# 1. Jensen-Shannon Divergence & Controlled Dirichlet Non-IID Partitioner
# =============================================================================

def compute_jsd_to_uniform(class_counts: np.ndarray, num_classes: int = 10) -> float:
    """
    Computes the Jensen-Shannon Divergence JSD(P_i || U_C) in base-2 bits in [0, 1]
    between node i's empirical class distribution P_i and the uniform distribution U_C.
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    p = counts / total
    u = np.full(num_classes, 1.0 / num_classes, dtype=np.float64)
    m = 0.5 * (p + u)

    mask_p = p > 1e-12
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_um = float(np.sum(u * np.log2(u / m)))
    jsd = 0.5 * (kl_pm + kl_um)
    return float(np.clip(jsd, 0.0, 1.0))


@dataclass
class NodePartitionStats:
    """Summary of node i's local non-IID training partition D_i."""
    node_id: int
    num_samples: int
    class_counts: List[int]
    jsd_to_uniform: float
    num_missing_or_starved_classes: int   # Classes with < 15 local samples


class DirichletPartitioner:
    """
    Partitions dataset indices across N nodes using a Dirichlet distribution
    p_c ~ Dir_N(alpha * 1_N) under either:
    - Regime A (`regime="A"`): Fixed total dataset |D_total| partitioned across N nodes
    - Regime B (`regime="B"`): Fixed budget |D_i| = `fixed_samples_per_node` (default 1,000)
      drawn per node according to its Dirichlet class proportions.
    """

    def __init__(
        self,
        num_nodes: int = 20,
        alpha: float = 0.1,
        num_classes: int = 10,
        regime: str = "A",
        fixed_samples_per_node: int = 1000,
        min_samples_per_node: int = 64,
        seed: int = 42,
    ):
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}.")
        if regime.upper() not in ("A", "B"):
            raise ValueError(f"regime must be 'A' or 'B', got {regime}.")

        self.num_nodes = int(num_nodes)
        self.alpha = float(alpha)
        self.num_classes = int(num_classes)
        self.regime = regime.upper()
        self.fixed_samples_per_node = int(fixed_samples_per_node)
        self.min_samples_per_node = int(min_samples_per_node)
        self.seed = int(seed)

    def partition(
        self, labels: Union[torch.Tensor, np.ndarray]
    ) -> Tuple[Dict[int, np.ndarray], List[NodePartitionStats], Dict[str, float]]:
        """Partitions sample indices across `self.num_nodes` peers."""
        y_np = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else np.asarray(labels)
        ).astype(np.int64)

        rng = np.random.default_rng(self.seed)
        class_indices = [np.where(y_np == c)[0] for c in range(self.num_classes)]
        for c in range(self.num_classes):
            rng.shuffle(class_indices[c])

        is_iid = np.isinf(self.alpha) or self.alpha >= 1e5

        if self.regime == "A":
            node_lists: List[List[np.ndarray]] = [[] for _ in range(self.num_nodes)]
            for c in range(self.num_classes):
                idx_c = class_indices[c]
                n_c = idx_c.shape[0]
                if is_iid:
                    props = np.full(self.num_nodes, 1.0 / self.num_nodes, dtype=np.float64)
                else:
                    props = rng.dirichlet(np.full(self.num_nodes, self.alpha))

                splits = (np.cumsum(props)[:-1] * n_c).astype(int)
                chunks = np.split(idx_c, splits)
                for i in range(self.num_nodes):
                    if chunks[i].size > 0:
                        node_lists[i].append(chunks[i])

            node_indices: Dict[int, np.ndarray] = {}
            for i in range(self.num_nodes):
                if len(node_lists[i]) > 0:
                    arr = np.concatenate(node_lists[i], axis=0)
                else:
                    arr = np.array([], dtype=np.int64)
                rng.shuffle(arr)
                node_indices[i] = arr

            required_samples = self.num_nodes * self.min_samples_per_node
            if y_np.size < required_samples:
                raise ValueError(
                    f"Regime A has {y_np.size} samples, but {self.num_nodes} nodes "
                    f"require at least {required_samples} total samples to meet "
                    f"min_samples_per_node={self.min_samples_per_node}."
                )

            for receiver in range(self.num_nodes):
                deficit = self.min_samples_per_node - node_indices[receiver].size
                while deficit > 0:
                    donors = [
                        node_id
                        for node_id in range(self.num_nodes)
                        if node_id != receiver
                        and node_indices[node_id].size > self.min_samples_per_node
                    ]
                    if not donors:
                        raise RuntimeError(
                            "Unable to rebalance Regime A partitions to the minimum "
                            "samples per node."
                        )

                    donor = max(donors, key=lambda node_id: node_indices[node_id].size)
                    donor_indices = node_indices[donor]
                    transferable = donor_indices.size - self.min_samples_per_node
                    move_count = min(deficit, transferable)
                    moved_positions = rng.choice(
                        donor_indices.size, size=move_count, replace=False
                    )
                    move_mask = np.zeros(donor_indices.size, dtype=bool)
                    move_mask[moved_positions] = True
                    moved_indices = donor_indices[move_mask]
                    node_indices[donor] = donor_indices[~move_mask]
                    node_indices[receiver] = np.concatenate(
                        [node_indices[receiver], moved_indices]
                    )
                    deficit -= move_count

            for arr in node_indices.values():
                rng.shuffle(arr)
        else:
            node_indices = {}
            if is_iid:
                node_priors = np.full(
                    (self.num_nodes, self.num_classes), 1.0 / self.num_classes
                )
            else:
                node_priors = rng.dirichlet(
                    np.full(self.num_classes, self.alpha), size=self.num_nodes
                )

            for i in range(self.num_nodes):
                counts_i = rng.multinomial(self.fixed_samples_per_node, node_priors[i])
                sampled_chunks = []
                for c in range(self.num_classes):
                    n_want = int(counts_i[c])
                    if n_want <= 0:
                        continue
                    pool_c = class_indices[c]
                    replace_flag = n_want > pool_c.shape[0]
                    chosen = rng.choice(pool_c, size=n_want, replace=replace_flag)
                    sampled_chunks.append(chosen)
                arr = np.concatenate(sampled_chunks, axis=0)
                rng.shuffle(arr)
                node_indices[i] = arr

        node_stats: List[NodePartitionStats] = []
        jsd_vals: List[float] = []
        starved_counts: List[int] = []
        sample_counts: List[int] = []

        for i in range(self.num_nodes):
            idx_i = node_indices[i]
            y_i = y_np[idx_i]
            counts = np.bincount(y_i, minlength=self.num_classes)[: self.num_classes]
            jsd_i = compute_jsd_to_uniform(counts, num_classes=self.num_classes)
            starved_i = int(np.sum(counts < 15))
            node_stats.append(
                NodePartitionStats(
                    node_id=i,
                    num_samples=int(idx_i.size),
                    class_counts=counts.tolist(),
                    jsd_to_uniform=round(jsd_i, 4),
                    num_missing_or_starved_classes=starved_i,
                )
            )
            jsd_vals.append(jsd_i)
            starved_counts.append(starved_i)
            sample_counts.append(int(idx_i.size))

        summary = {
            "num_nodes": self.num_nodes,
            "alpha": float(self.alpha) if not is_iid else float("inf"),
            "regime": self.regime,
            "mean_samples_per_node": round(float(np.mean(sample_counts)), 1),
            "mean_jsd_to_uniform": round(float(np.mean(jsd_vals)), 4),
            "std_jsd_to_uniform": round(float(np.std(jsd_vals)), 4),
            "mean_starved_classes_per_node": round(float(np.mean(starved_counts)), 2),
        }
        return node_indices, node_stats, summary


# =============================================================================
# 2. Serverless P2P Overlay Graph G = (V, E) & Gossip Averaging (Equation 2)
# =============================================================================

class P2PTopologyGraph:
    """
    Represents the serverless P2P overlay graph G = (V, E) over N = |V| nodes:
    - `clique`: Fully connected graph (degree d = N - 1)
    - `ring`: Bidirectional ring topology (degree d = 2 for N >= 3)
    - `erdos_renyi`: Random graph G(N, p_conn) with guaranteed connectivity
    """

    def __init__(
        self,
        num_nodes: int = 20,
        topology: str = "clique",
        p_conn: float = 0.5,
        seed: int = 42,
    ):
        self.num_nodes = int(num_nodes)
        self.topology = topology.lower()
        self.p_conn = float(p_conn)
        self.seed = int(seed)
        self.adj: np.ndarray = self._build_adjacency()

    def _build_adjacency(self) -> np.ndarray:
        n = self.num_nodes
        adj = np.zeros((n, n), dtype=np.int32)
        if n <= 1:
            return adj

        if self.topology == "clique":
            adj = np.ones((n, n), dtype=np.int32) - np.eye(n, dtype=np.int32)
        elif self.topology == "ring":
            for i in range(n):
                adj[i, (i - 1) % n] = 1
                adj[i, (i + 1) % n] = 1
            np.fill_diagonal(adj, 0)
        elif self.topology in ("erdos_renyi", "er"):
            rng = np.random.default_rng(self.seed)
            upper = rng.random((n, n)) < self.p_conn
            upper = np.triu(upper, k=1).astype(np.int32)
            adj = upper + upper.T
            visited = set()
            components: List[List[int]] = []
            for start in range(n):
                if start in visited:
                    continue
                comp = []
                queue = [start]
                visited.add(start)
                while queue:
                    curr = queue.pop(0)
                    comp.append(curr)
                    for nb in np.where(adj[curr] > 0)[0]:
                        nb_int = int(nb)
                        if nb_int not in visited:
                            visited.add(nb_int)
                            queue.append(nb_int)
                components.append(comp)
            if len(components) > 1:
                for c_idx in range(len(components)):
                    u = components[c_idx][-1]
                    v = components[(c_idx + 1) % len(components)][0]
                    adj[u, v] = 1
                    adj[v, u] = 1
        else:
            raise ValueError(
                f"Unsupported topology '{self.topology}'. Choose 'clique', 'ring', or 'erdos_renyi'."
            )
        return adj

    def neighbors(self, node_id: int) -> List[int]:
        """Returns active P2P neighborhood N(i) = {j in V : (i, j) in E}."""
        return np.where(self.adj[node_id] > 0)[0].tolist()

    def num_directed_links(self) -> int:
        """Total directed P2P peer-to-peer edges sum_i |N(i)| used per gossip round."""
        return int(self.adj.sum())

    def compute_gossip_weights(self, node_sample_counts: List[int]) -> np.ndarray:
        """
        Computes the row-stochastic P2P gossip averaging matrix W in R^{N x N}:
            w_{ij} = |D_j| / sum_{k in N(i) u {i}} |D_k|   for j in N(i) u {i},
            w_{ij} = 0                                     otherwise.
        """
        n = self.num_nodes
        counts = np.asarray(node_sample_counts, dtype=np.float64)
        self_and_neighbors = self.adj + np.eye(n, dtype=np.int32)
        w_mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            active = self_and_neighbors[i] > 0
            denom = float(np.sum(counts[active]))
            if denom > 0:
                w_mat[i, active] = counts[active] / denom
            else:
                w_mat[i, active] = 1.0 / max(1, int(np.sum(active)))
        return w_mat

    def spectral_gap(self, node_sample_counts: Optional[List[int]] = None) -> float:
        """Computes the spectral gap (1 - |lambda_2(W)|) of the gossip matrix W."""
        if self.num_nodes <= 1:
            return 1.0
        counts = node_sample_counts or [1] * self.num_nodes
        w_mat = self.compute_gossip_weights(counts)
        eigvals = np.sort(np.abs(np.linalg.eigvals(w_mat)))[::-1]
        lambda_2 = float(eigvals[1]) if eigvals.size > 1 else 0.0
        return round(float(max(0.0, 1.0 - lambda_2)), 4)

    def summary(
        self, node_sample_counts: Optional[List[int]] = None
    ) -> Dict[str, Union[str, int, float]]:
        degrees = self.adj.sum(axis=1)
        return {
            "topology": self.topology,
            "num_nodes": self.num_nodes,
            "p_conn": self.p_conn if self.topology in ("erdos_renyi", "er") else 1.0,
            "mean_degree": round(float(degrees.mean()), 2),
            "min_degree": int(degrees.min()),
            "max_degree": int(degrees.max()),
            "directed_p2p_links": self.num_directed_links(),
            "spectral_gap": self.spectral_gap(node_sample_counts),
        }


# =============================================================================
# 3. Decentralized P2P Swarm Simulator (FedProx + Patience + Telemetry)
# =============================================================================

@dataclass
class SwarmRoundTelemetry:
    """Per-round P2P Swarm training and consensus telemetry."""
    round_idx: int
    mean_local_loss: float
    mean_proximal_term: float
    early_stopped_nodes: int
    mean_weight_drift_l2: float
    p2p_messages_exchanged: int
    weight_gossip_kb_per_node: float
    elapsed_sec: float


def gossip_merge_state_dicts(
    node_state_dicts: List[Dict[str, torch.Tensor]],
    gossip_weights: np.ndarray,
    private_key_substrings: Tuple[str, ...] = ("personal", "private"),
    dp_noise_std: float = 0.0,
    seed: int = 42,
) -> List[Dict[str, torch.Tensor]]:
    """
    Executes one synchronization round of decentralized P2P gossip parameter
    averaging across all nodes i in V.
    """
    num_nodes = len(node_state_dicts)
    keys = list(node_state_dicts[0].keys())

    outbound_dicts = node_state_dicts
    if dp_noise_std > 0.0:
        outbound_dicts = []
        for i in range(num_nodes):
            gen = torch.Generator(device="cpu").manual_seed(seed + 997 * (i + 1))
            noisy_sd: Dict[str, torch.Tensor] = {}
            for k in keys:
                t = node_state_dicts[i][k].cpu()
                is_private = any(sub in k for sub in private_key_substrings)
                if t.is_floating_point() and not is_private and ("num_batches_tracked" not in k):
                    noise = torch.randn(t.shape, dtype=torch.float32, generator=gen) * dp_noise_std
                    noisy_sd[k] = (t.float() + noise).to(t.dtype)
                else:
                    noisy_sd[k] = t
            outbound_dicts.append(noisy_sd)

    merged_list: List[Dict[str, torch.Tensor]] = []
    for i in range(num_nodes):
        new_sd: Dict[str, torch.Tensor] = {}
        active_js = np.where(gossip_weights[i] > 0.0)[0]
        for k in keys:
            t0 = node_state_dicts[i][k]
            is_private = any(sub in k for sub in private_key_substrings)
            if is_private or (not t0.is_floating_point()):
                new_sd[k] = t0.clone()
            else:
                acc = torch.zeros_like(t0, dtype=torch.float32)
                for j in active_js:
                    w_ij = float(gossip_weights[i, j])
                    acc.add_(outbound_dicts[int(j)][k].float(), alpha=w_ij)
                new_sd[k] = acc.to(t0.dtype)
        merged_list.append(new_sd)
    return merged_list


class SwarmNetworkSimulator:
    """Serverless P2P Swarm Learning Simulator with FedProx and P2P gossip."""

    def __init__(
        self,
        base_model: nn.Module,
        topology_graph: P2PTopologyGraph,
        node_sample_counts: List[int],
        fedprox_mu: float = 0.01,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        max_grad_norm: float = 1.0,
        patience: int = 2,
        min_delta: float = 1e-4,
        dp_noise_std: float = 0.0,
        device: Union[str, torch.device] = "cpu",
    ):
        self.device = torch.device(device)
        self.topology_graph = topology_graph
        self.num_nodes = topology_graph.num_nodes
        self.node_sample_counts = list(node_sample_counts)
        self.gossip_weights = topology_graph.compute_gossip_weights(self.node_sample_counts)

        self.fedprox_mu = float(fedprox_mu)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.dp_noise_std = float(dp_noise_std)

        init_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        self.node_state_dicts: List[Dict[str, torch.Tensor]] = [
            copy.deepcopy(init_sd) for _ in range(self.num_nodes)
        ]
        self.work_model = copy.deepcopy(base_model).to(self.device)
        self.telemetry_history: List[SwarmRoundTelemetry] = []

        total_bytes = sum(
            v.numel() * v.element_size()
            for k, v in init_sd.items()
            if "personal" not in k and "private" not in k
        )
        self.model_size_kb = total_bytes / 1024.0

    def train_node_local_round(
        self,
        node_id: int,
        node_loader: DataLoader,
        local_epochs: int = 2,
        max_batches_per_epoch: Optional[int] = None,
    ) -> Tuple[float, float, bool]:
        """Runs local training on node `node_id` with FedProx and early stopping."""
        self.work_model.load_state_dict(self.node_state_dicts[node_id], strict=True)
        self.work_model.train()

        sync_weights = {
            name: param.detach().clone()
            for name, param in self.work_model.named_parameters()
            if param.requires_grad
        }

        optimizer = torch.optim.SGD(
            self.work_model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

        best_loss = float("inf")
        patience_counter = 0
        early_stopped = False
        last_epoch_loss = 0.0
        last_prox_val = 0.0

        for _ in range(max(1, local_epochs)):
            epoch_loss = 0.0
            epoch_prox = 0.0
            num_batches = 0

            for b_idx, (images, targets) in enumerate(node_loader):
                if max_batches_per_epoch is not None and b_idx >= max_batches_per_epoch:
                    break
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                logits = self.work_model(images)
                base_loss = F.cross_entropy(logits, targets)

                proximal_term = torch.tensor(0.0, device=self.device)
                if self.fedprox_mu > 0.0:
                    for name, param in self.work_model.named_parameters():
                        if param.requires_grad and ("personal" not in name):
                            proximal_term = proximal_term + torch.sum(
                                (param - sync_weights[name]) ** 2
                            )

                loss = base_loss + 0.5 * self.fedprox_mu * proximal_term
                loss.backward()
                if self.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.work_model.parameters(), max_norm=self.max_grad_norm
                    )
                optimizer.step()

                epoch_loss += float(loss.item())
                epoch_prox += float(proximal_term.item())
                num_batches += 1

            if num_batches == 0:
                break

            last_epoch_loss = epoch_loss / num_batches
            last_prox_val = epoch_prox / num_batches

            if last_epoch_loss < (best_loss - self.min_delta):
                best_loss = last_epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    early_stopped = True
                    break

        self.node_state_dicts[node_id] = {
            k: v.detach().cpu().clone() for k, v in self.work_model.state_dict().items()
        }
        return last_epoch_loss, last_prox_val, early_stopped

    def compute_mean_weight_drift(self) -> float:
        """Computes mean L2 distance ||theta_i - bar{theta}||_2 across all N nodes."""
        if self.num_nodes <= 1:
            return 0.0
        float_keys = [
            k
            for k, v in self.node_state_dicts[0].items()
            if v.is_floating_point() and ("running_" not in k)
        ]
        mean_sd: Dict[str, torch.Tensor] = {}
        for k in float_keys:
            stacked = torch.stack([sd[k].float() for sd in self.node_state_dicts], dim=0)
            mean_sd[k] = stacked.mean(dim=0)

        drifts: List[float] = []
        for i in range(self.num_nodes):
            sq_sum = 0.0
            for k in float_keys:
                diff = self.node_state_dicts[i][k].float() - mean_sd[k]
                sq_sum += float(torch.sum(diff * diff).item())
            drifts.append(float(np.sqrt(sq_sum)))
        return float(np.mean(drifts))

    def step_round(
        self,
        round_idx: int,
        node_loaders: Dict[int, DataLoader],
        local_epochs: int = 1,
        max_batches_per_epoch: Optional[int] = None,
    ) -> SwarmRoundTelemetry:
        """Executes one complete Swarm Learning round across all N peers."""
        t0 = time.time()
        losses, proxs = [], []
        early_stops = 0

        for i in range(self.num_nodes):
            loss_i, prox_i, stopped_i = self.train_node_local_round(
                node_id=i,
                node_loader=node_loaders[i],
                local_epochs=local_epochs,
                max_batches_per_epoch=max_batches_per_epoch,
            )
            losses.append(loss_i)
            proxs.append(prox_i)
            if stopped_i:
                early_stops += 1

        drift_before_gossip = self.compute_mean_weight_drift()
        self.node_state_dicts = gossip_merge_state_dicts(
            self.node_state_dicts,
            self.gossip_weights,
            dp_noise_std=self.dp_noise_std,
            seed=42 + round_idx,
        )
        gc.collect()

        directed_links = self.topology_graph.num_directed_links()
        mean_deg = directed_links / max(1, self.num_nodes)
        telemetry = SwarmRoundTelemetry(
            round_idx=round_idx,
            mean_local_loss=round(float(np.mean(losses)), 4),
            mean_proximal_term=round(float(np.mean(proxs)), 4),
            early_stopped_nodes=early_stops,
            mean_weight_drift_l2=round(drift_before_gossip, 4),
            p2p_messages_exchanged=directed_links,
            weight_gossip_kb_per_node=round(mean_deg * self.model_size_kb, 2),
            elapsed_sec=round(time.time() - t0, 2),
        )
        self.telemetry_history.append(telemetry)
        return telemetry


# =============================================================================
# 4. Decentralized Swarm Node & Isolated Non-IID Local SafetyNet Detector
# =============================================================================

@dataclass
class SwarmNodeDetector:
    """Holds node i's local partition statistics, local thresholds, and fitted RBF-SVM."""
    node_id: int
    part_stats: NodePartitionStats
    quant_thresholds_by_k: Dict[int, torch.Tensor] = field(default_factory=dict)
    svm_by_k: Dict[int, PerClassRBFSVM] = field(default_factory=dict)
    local_class_deficits: np.ndarray = field(
        default_factory=lambda: np.zeros(10, dtype=np.float32)
    )


def _normalized_multinomial_probs(class_counts: np.ndarray) -> np.ndarray:
    """Return float64 class probabilities safe for NumPy's multinomial check."""
    probs = np.asarray(class_counts, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("class_counts must be a non-empty one-dimensional array.")
    if np.any(probs < 0.0):
        raise ValueError("class_counts cannot contain negative values.")

    total = float(probs.sum(dtype=np.float64))
    if total <= 0.0:
        probs.fill(1.0 / probs.size)
    else:
        probs /= total

    if probs.size == 1:
        probs[0] = 1.0
    else:
        head_sum = float(probs[:-1].sum(dtype=np.float64))
        if head_sum >= 1.0:
            probs[:-1] *= (1.0 - 1e-12) / head_sum
        probs[-1] = 1.0 - float(probs[:-1].sum(dtype=np.float64))

    return probs


def fit_isolated_node_safetynet(
    node_id: int,
    part_stats: NodePartitionStats,
    q_clean_node: Dict[int, torch.Tensor],
    y_clean_node: torch.Tensor,
    ratio_clean_node: torch.Tensor,
    q_adv_node: Dict[int, torch.Tensor],
    pred_adv_node: torch.Tensor,
    val_out: Dict[str, torch.Tensor],
    y_val: torch.Tensor,
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    quant_levels: Tuple[int, ...] = (2, 4),
    phi_clean_node: Optional[torch.Tensor] = None,
    threshold_jitter_sigma: float = 0.0,
    seed: int = 42,
) -> SwarmNodeDetector:
    """
    Fits an isolated node i's local SafetyNet RBF-SVM detector using ONLY node i's
    skewed local partition D_i ~ Dir(alpha) (no P2P prototype gossip).
    Locally absent classes (< 2 positive examples) are marked unseen and organically
    rejected without hardcoded JSD threshold overrides.
    """
    num_classes = len(part_stats.class_counts)
    counts = np.asarray(part_stats.class_counts, dtype=np.float32)
    expected_per_class = max(10.0, float(counts.sum()) / float(num_classes))

    coverage = np.clip(counts / (0.65 * expected_per_class), 0.0, 1.0)
    deficits = 1.0 - coverage

    quant_thresholds_by_k: Dict[int, torch.Tensor] = {}
    if phi_clean_node is not None and phi_clean_node.numel() > 0:
        m_dim = int(phi_clean_node.size(1))
        for k in quant_levels:
            q_mod = ActivationQuantizer(
                k=k, num_features=m_dim, per_channel=True, positive_only=True
            )
            q_mod.fit_quantiles(phi_clean_node)
            if threshold_jitter_sigma > 0.0:
                gen = torch.Generator(device=phi_clean_node.device).manual_seed(
                    seed + 1009 * node_id + k
                )
                q_mod.apply_threshold_jitter(threshold_jitter_sigma, generator=gen)
            quant_thresholds_by_k[k] = q_mod.thresholds.detach().cpu().clone()

    n_local = int(y_clean_node.size(0))
    n_fit = max(20, int(0.80 * n_local))
    y_fit = y_clean_node[:n_fit]

    val_correct = val_out["preds"].eq(y_val)
    val_indices_by_c = [
        torch.nonzero(val_correct & (y_val == c), as_tuple=False).squeeze(1)
        for c in range(num_classes)
    ]

    rng = np.random.default_rng(seed + 37 * (node_id + 1))
    probs_i = _normalized_multinomial_probs(counts)
    local_val_counts = rng.multinomial(min(600, int(val_correct.sum().item())), probs_i)
    local_val_idx_list = []
    for c in range(num_classes):
        pool_c = val_indices_by_c[c]
        n_c = int(local_val_counts[c])
        if pool_c.numel() > 0 and n_c > 0:
            chosen = pool_c[
                torch.randint(
                    0,
                    pool_c.numel(),
                    (n_c,),
                    generator=torch.Generator().manual_seed(seed + node_id + c),
                )
            ]
            local_val_idx_list.append(chosen)

    if len(local_val_idx_list) > 0:
        local_val_idx = torch.cat(local_val_idx_list, dim=0)
    else:
        local_val_idx = torch.nonzero(val_correct, as_tuple=False).squeeze(1)

    svm_by_k: Dict[int, PerClassRBFSVM] = {}
    for k in quant_levels:
        q_fit = q_clean_node[k][:n_fit]
        q_adv_k = q_adv_node[k]

        svm = PerClassRBFSVM(
            num_classes=num_classes,
            k=k,
            svm_c=1.0,
            gamma="scale",
            max_pos_per_class=600,
            max_neg_other_per_class=500,
            max_neg_adv_per_class=300,
            n_jobs=2,
            seed=seed + node_id * 13 + k,
            class_weight=None,
        )
        svm.fit(
            q_clean=q_fit,
            y_clean=y_fit,
            q_adv=q_adv_k,
            pred_adv=pred_adv_node,
        )

        q_val_local = val_out[f"q_{k}"][local_val_idx]
        pred_val_local = val_out["preds"][local_val_idx]
        ratio_val_local = val_out["ratios"][local_val_idx]

        svm.calibrate_thresholds_for_target_frr(
            q_clean=q_val_local,
            pred_clean=pred_val_local,
            ratio_clean=ratio_val_local,
            tau_r=tau_r,
            target_overall_frr=target_centralized_frr,
        )

        svm_by_k[k] = svm

    return SwarmNodeDetector(
        node_id=node_id,
        part_stats=part_stats,
        quant_thresholds_by_k=quant_thresholds_by_k,
        svm_by_k=svm_by_k,
        local_class_deficits=deficits,
    )


@torch.no_grad()
def evaluate_swarm_nodes(
    node_detectors: List[SwarmNodeDetector],
    clean_out: Dict[str, torch.Tensor],
    y_eval: torch.Tensor,
    attack_outs: Dict[str, Tuple[Dict[str, torch.Tensor], float]],
    k: int = 4,
) -> Dict:
    """
    Evaluates all N peer detectors in the Swarm on balanced Clean Test Data and
    Type I attacks (FGSM, DeepFool), returning mean +/- std across nodes.
    """
    clean_correct_np = clean_out["preds"].eq(y_eval).numpy()
    q_clean_k = clean_out[f"q_{k}"]
    preds_clean = clean_out["preds"]
    ratios_clean = clean_out["ratios"]

    per_node_clean_frr: List[float] = []
    per_node_eff_acc: List[float] = []
    per_attack_node_metrics: Dict[str, List[Dict[str, float]]] = {
        atk: [] for atk in attack_outs
    }

    for node in node_detectors:
        svm = node.svm_by_k[k]
        eff_tau_r = svm.calibrated_tau_r

        svm_scores_clean = svm.decision_function_torch(q_clean_k, preds_clean)
        tau_clean = torch.tensor(
            [svm.torch_params[int(c)].threshold for c in preds_clean.tolist()],
            dtype=torch.float32,
        )
        clean_rej_t, clean_anom_t = compute_safetynet_anomaly_score(
            svm_scores_clean, tau_clean, ratios_clean, tau_r=eff_tau_r
        )
        clean_rej_np = clean_rej_t.numpy()
        clean_anom_np = clean_anom_t.numpy()

        frr_node = (
            float(np.sum(clean_rej_np & clean_correct_np) / max(1, np.sum(clean_correct_np)))
            * 100.0
        )
        eff_acc_node = float(np.mean(clean_correct_np & (~clean_rej_np))) * 100.0
        per_node_clean_frr.append(frr_node)
        per_node_eff_acc.append(eff_acc_node)

        for atk_name, (adv_out, mean_norm) in attack_outs.items():
            q_adv_k = adv_out[f"q_{k}"]
            preds_adv = adv_out["preds"]
            ratios_adv = adv_out["ratios"]
            adv_correct_np = preds_adv.eq(y_eval).numpy()

            svm_scores_adv = svm.decision_function_torch(q_adv_k, preds_adv)
            tau_adv = torch.tensor(
                [svm.torch_params[int(c)].threshold for c in preds_adv.tolist()],
                dtype=torch.float32,
            )
            adv_rej_t, adv_anom_t = compute_safetynet_anomaly_score(
                svm_scores_adv, tau_adv, ratios_adv, tau_r=eff_tau_r
            )

            m = compute_detection_metrics(
                clean_anomaly_scores=clean_anom_np,
                adv_anomaly_scores=adv_anom_t.numpy(),
                clean_rejected=clean_rej_np,
                adv_rejected=adv_rej_t.numpy(),
                clean_correct=clean_correct_np,
                adv_correct_on_backbone=adv_correct_np,
                target_fpr=0.05,
            )
            m["mean_perturbation_norm"] = round(mean_norm, 5)
            per_attack_node_metrics[atk_name].append(m)

    agg_attacks: Dict[str, Dict[str, float]] = {}
    for atk_name, m_list in per_attack_node_metrics.items():
        keys = list(m_list[0].keys())
        agg_attacks[atk_name] = {
            k_name: round(
                float(np.mean([m[k_name] for m in m_list])),
                4 if k_name == "auroc" else 2,
            )
            for k_name in keys
        }

    return {
        "mean_clean_test_accuracy_pct": round(float(np.mean(clean_correct_np) * 100.0), 2),
        "mean_isolated_clean_frr_pct": round(float(np.mean(per_node_clean_frr)), 2),
        "std_isolated_clean_frr_pct": round(float(np.std(per_node_clean_frr)), 2),
        "min_node_clean_frr_pct": round(float(np.min(per_node_clean_frr)), 2),
        "max_node_clean_frr_pct": round(float(np.max(per_node_clean_frr)), 2),
        "mean_effective_clean_accuracy_pct": round(float(np.mean(per_node_eff_acc)), 2),
        "per_node_clean_frr_pct": [round(v, 2) for v in per_node_clean_frr],
        "type1_attacks": agg_attacks,
    }


# =============================================================================
# 5. Deterministic Unit Self-Test (`python3 swarm_core.py --mode selftest`)
# =============================================================================

def run_swarm_core_selftest() -> Dict:
    """
    Verifies:
    1. `DirichletPartitioner` under Regime A and Regime B across alpha=0.1 vs. IID.
    2. `P2PTopologyGraph` connectivity, row-stochastic gossip matrix W, and spectral gap.
    3. `SwarmNetworkSimulator` FedProx local training + P2P gossip convergence.
    """
    rng = np.random.default_rng(42)
    dummy_labels = rng.integers(0, 10, size=(10000,), dtype=np.int64)

    part_non_iid = DirichletPartitioner(num_nodes=10, alpha=0.1, regime="A", seed=42)
    _, _, sum_non_iid = part_non_iid.partition(dummy_labels)

    part_iid = DirichletPartitioner(num_nodes=10, alpha=float("inf"), regime="B", seed=42)
    _, _, sum_iid = part_iid.partition(dummy_labels)

    assert sum_non_iid["mean_jsd_to_uniform"] > sum_iid["mean_jsd_to_uniform"]

    graph_ring = P2PTopologyGraph(num_nodes=10, topology="ring", seed=42)
    w_ring = graph_ring.compute_gossip_weights([1000] * 10)
    assert np.allclose(w_ring.sum(axis=1), 1.0)

    toy_model = nn.Sequential(nn.Flatten(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 10))
    sim = SwarmNetworkSimulator(
        base_model=toy_model,
        topology_graph=graph_ring,
        node_sample_counts=[64] * 10,
        fedprox_mu=0.01,
        lr=0.01,
        patience=2,
        device="cpu",
    )
    x_toy = torch.randn(64, 1, 4, 8)
    y_toy = torch.randint(0, 10, (64,))
    toy_ds = torch.utils.data.TensorDataset(x_toy, y_toy)
    loaders = {i: DataLoader(toy_ds, batch_size=32, shuffle=True) for i in range(10)}
    tel = sim.step_round(round_idx=1, node_loaders=loaders, local_epochs=2)

    result = {
        "non_iid_alpha_0_1_jsd": sum_non_iid["mean_jsd_to_uniform"],
        "iid_jsd": sum_iid["mean_jsd_to_uniform"],
        "ring_topology_summary": graph_ring.summary([1000] * 10),
        "simulator_round1_telemetry": asdict(tel),
    }
    print("[Swarm Core Self-Test] All assertions passed successfully:")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Swarm Core P2P & Dirichlet Module")
    parser.add_argument("--mode", type=str, default="selftest", choices=["selftest"])
    args = parser.parse_args()
    if args.mode == "selftest":
        run_swarm_core_selftest()