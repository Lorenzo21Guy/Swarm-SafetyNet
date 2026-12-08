#!/usr/bin/env python3
"""
prototype_gossip.py — Reusable Swarm-SafetyNet Quantized Summary & Medoid Gossip (Phases 4–5)
=============================================================================================
Course: CSCI 6960 — Security and Privacy in Machine Learning (Fall 2026)
Author: Lorenzo Carta (cartal@rpi.edu, RCS ID: cartal)

Implements the proposed Swarm-SafetyNet protocol and baselines:
1. Quantized Activation Summary & Boundary Medoid Extraction:
   - Quantized class centroid, m_med in {1, 5, 10} medoids via k-medoids (PAM),
     and per-coordinate 1-bit variance bitmask.
2. P2P Quantized Summary Gossip & Bandwidth Profiler.
3. Manifold-Aligned Local RBF-SVM + Ratio Gate calibrated to the exact same
   validation FRR target as centralized SafetyNet (no artificial FRR discount).
4. Continuous Mahalanobis Gossip Baseline (Lee et al., NeurIPS 2018).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from safetynet_core import ActivationQuantizer
from safetynet_svm import (
    PerClassRBFSVM,
    compute_detection_metrics,
)
from swarm_core import (
    NodePartitionStats,
    P2PTopologyGraph,
    SwarmNodeDetector,
    _normalized_multinomial_probs,
)


# =============================================================================
# 1. Fast Hamming / L2 k-Medoids & Quantized Summary Packet Extraction
# =============================================================================

@dataclass
class ClassPrototypeEntry:
    """Compact quantized summary & boundary medoids for class c on node i."""
    class_idx: int
    sample_count: int
    centroid: np.ndarray          # Shape: (m,), uint8 in {0, ..., k-1}
    medoids: np.ndarray           # Shape: (n_med, m), uint8 in {0, ..., k-1}
    variance_bitmask: np.ndarray  # Shape: (m,), uint8 in {0, 1}


@dataclass
class NodeGossipPacket:
    """Compact P2P summary packet P_i exchanged by node i."""
    node_id: int
    k: int
    num_features_m: int
    m_med: int
    classes: Dict[int, ClassPrototypeEntry] = field(default_factory=dict)

    def payload_bytes(self) -> int:
        """Computes exact bit-packed P2P packet size in bytes."""
        bits_per_val = 1 if self.k <= 2 else 2
        bytes_per_vec = int(np.ceil((self.num_features_m * bits_per_val) / 8.0))
        bytes_var_mask = int(np.ceil(self.num_features_m / 8.0))
        total_bytes = 8  # Packet header (node_id, k, m, m_med)
        for entry in self.classes.values():
            num_vecs = max(1, int(entry.medoids.shape[0]))
            total_bytes += 4 + num_vecs * bytes_per_vec + bytes_var_mask
        return total_bytes


def compute_fast_k_medoids(
    q_c: np.ndarray,
    m_med: int,
    seed: int = 42,
    max_candidates: int = 250,
    max_iter: int = 12,
) -> np.ndarray:
    """
    Computes `m_med` representative boundary & interior medoids in Hamming / L2
    space over quantized class activations `q_c` of shape (N_c, m).
    """
    n_c, m = q_c.shape
    if n_c == 0:
        return np.zeros((0, m), dtype=np.uint8)
    if m_med <= 1:
        centroid = np.rint(q_c.mean(axis=0)).astype(np.float32)
        dists = np.sum((q_c - centroid[None, :]) ** 2, axis=1)
        best_idx = int(np.argmin(dists))
        return q_c[best_idx : best_idx + 1].astype(np.uint8)
    if n_c <= m_med:
        return q_c.astype(np.uint8)

    rng = np.random.default_rng(seed)
    if n_c > max_candidates:
        sub_idx = rng.choice(n_c, size=max_candidates, replace=False)
        pts = q_c[sub_idx].astype(np.float32)
    else:
        pts = q_c.astype(np.float32)

    n_pts = pts.shape[0]
    dist_mat = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)

    centroid = pts.mean(axis=0, keepdims=True)
    first_idx = int(np.argmin(np.sum((pts - centroid) ** 2, axis=1)))
    medoid_indices = [first_idx]

    min_dists = dist_mat[:, first_idx].copy()
    for _ in range(1, min(m_med, n_pts)):
        probs = min_dists + 1e-6
        probs[medoid_indices] = 0.0
        if probs.sum() <= 0.0:
            remaining = [idx for idx in range(n_pts) if idx not in medoid_indices]
            nxt = int(rng.choice(remaining))
        else:
            noise = rng.uniform(0.95, 1.05, size=n_pts)
            nxt = int(np.argmax(probs * noise))
        medoid_indices.append(nxt)
        min_dists = np.minimum(min_dists, dist_mat[:, nxt])

    medoid_idx_arr = np.array(medoid_indices, dtype=np.int64)

    for _ in range(max_iter):
        d_to_meds = dist_mat[:, medoid_idx_arr]
        labels = np.argmin(d_to_meds, axis=1)
        changed = False
        for k_idx in range(len(medoid_idx_arr)):
            cluster_members = np.where(labels == k_idx)[0]
            if cluster_members.size == 0:
                continue
            sub_d = dist_mat[np.ix_(cluster_members, cluster_members)]
            within_sums = sub_d.sum(axis=1)
            best_member = int(cluster_members[int(np.argmin(within_sums))])
            if best_member != medoid_idx_arr[k_idx]:
                medoid_idx_arr[k_idx] = best_member
                changed = True
        if not changed:
            break

    return np.rint(pts[medoid_idx_arr]).astype(np.uint8)


def extract_node_gossip_packet(
    node_id: int,
    q_clean_node: Union[torch.Tensor, np.ndarray],
    y_clean_node: Union[torch.Tensor, np.ndarray],
    k: int = 4,
    m_med: int = 5,
    num_classes: int = 10,
    min_samples_for_prototype: int = 2,
    seed: int = 42,
) -> NodeGossipPacket:
    """
    Extracts node i's compact quantized summary packet across all locally
    present classes c with |D_{i,c}| >= `min_samples_for_prototype`.
    """
    q_np = (
        q_clean_node.detach().cpu().numpy()
        if isinstance(q_clean_node, torch.Tensor)
        else np.asarray(q_clean_node)
    ).astype(np.float32)
    y_np = (
        y_clean_node.detach().cpu().numpy()
        if isinstance(y_clean_node, torch.Tensor)
        else np.asarray(y_clean_node)
    ).astype(np.int64)

    m_dim = int(q_np.shape[1])
    packet = NodeGossipPacket(
        node_id=node_id, k=k, num_features_m=m_dim, m_med=m_med, classes={}
    )

    for c in range(num_classes):
        mask_c = y_np == c
        n_c = int(np.sum(mask_c))
        if n_c < min_samples_for_prototype:
            continue
        q_c = q_np[mask_c]
        centroid_c = np.clip(np.rint(q_c.mean(axis=0)), 0, k - 1).astype(np.uint8)
        medoids_c = compute_fast_k_medoids(
            q_c, m_med=m_med, seed=seed + 53 * (node_id + 1) + c
        )
        coord_std = q_c.std(axis=0)
        med_std = float(np.median(coord_std))
        var_mask = (coord_std > max(0.15, med_std)).astype(np.uint8)

        packet.classes[c] = ClassPrototypeEntry(
            class_idx=c,
            sample_count=n_c,
            centroid=centroid_c,
            medoids=medoids_c,
            variance_bitmask=var_mask,
        )

    return packet


# =============================================================================
# 2. Multi-Hop P2P Summary Gossip Engine & Bandwidth Profiler
# =============================================================================

def exchange_prototypes_over_p2p(
    node_packets: Dict[int, NodeGossipPacket],
    topology_graph: P2PTopologyGraph,
    e_gossip: int = 5,
    total_local_epochs: int = 20,
) -> Tuple[Dict[int, Dict[int, NodeGossipPacket]], Dict[str, float]]:
    """
    Simulates P2P summary gossip over `topology_graph` every `e_gossip` local
    epochs across `total_local_epochs`.
    """
    num_nodes = topology_graph.num_nodes
    num_rounds_h = max(1, int(total_local_epochs // max(1, e_gossip)))

    known_packets: Dict[int, Dict[int, NodeGossipPacket]] = {
        i: {i: node_packets[i]} for i in node_packets
    }

    total_bytes_per_round = 0
    for i in node_packets:
        deg_i = len(topology_graph.neighbors(i))
        total_bytes_per_round += deg_i * node_packets[i].payload_bytes()

    for _ in range(num_rounds_h):
        next_known: Dict[int, Dict[int, NodeGossipPacket]] = {
            i: dict(known_packets[i]) for i in known_packets
        }
        for i in known_packets:
            for nb in topology_graph.neighbors(i):
                if nb in known_packets:
                    for origin_id, pkt in known_packets[nb].items():
                        if origin_id not in next_known[i]:
                            next_known[i][origin_id] = pkt
        known_packets = next_known

    received_by_node: Dict[int, Dict[int, NodeGossipPacket]] = {
        i: {pid: pkt for pid, pkt in known_packets[i].items() if pid != i}
        for i in known_packets
    }

    mean_peers_reached = float(
        np.mean([len(received_by_node[i]) for i in received_by_node])
    )
    mean_pkt_kb = float(
        np.mean([node_packets[i].payload_bytes() / 1024.0 for i in node_packets])
    )
    kb_per_node_per_round = mean_pkt_kb
    directed_link_kb_per_node = (total_bytes_per_round / max(1, num_nodes)) / 1024.0

    bandwidth_stats = {
        "e_gossip_epochs": int(e_gossip),
        "gossip_rounds_H": int(num_rounds_h),
        "mean_packet_size_kb": round(mean_pkt_kb, 3),
        "p2p_bandwidth_kb_per_node_per_round": round(kb_per_node_per_round, 3),
        "directed_link_kb_per_node_per_round": round(directed_link_kb_per_node, 3),
        "total_network_gossip_kb_per_round": round(total_bytes_per_round / 1024.0, 3),
        "mean_distinct_peers_reached": round(mean_peers_reached, 2),
    }
    return received_by_node, bandwidth_stats


# =============================================================================
# 3. Synthesizing Gossiped Support Vectors & Fitting Swarm-SafetyNet
# =============================================================================

def build_augmented_positive_support(
    received_packets: Dict[int, NodeGossipPacket],
    num_classes: int = 10,
    k: int = 4,
    m_med: int = 5,
    replicas_per_prototype: int = 6,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[int, int], Dict[int, float]]:
    """
    Constructs the gossiped positive activation reference set U_{j in N_H(i)} P_j
    for node i across each class c in {0, ..., C-1}.
    """
    rng = np.random.default_rng(seed)
    extra_pos_by_class: Dict[int, np.ndarray] = {}
    gossiped_sample_counts: Dict[int, int] = {c: 0 for c in range(num_classes)}
    peer_diversity_by_class: Dict[int, float] = {c: 0.0 for c in range(num_classes)}

    for c in range(num_classes):
        vecs_c: List[np.ndarray] = []
        total_n_c = 0
        contributing_peers = 0

        for peer_id, pkt in received_packets.items():
            if c not in pkt.classes:
                continue
            entry = pkt.classes[c]
            total_n_c += int(entry.sample_count)
            contributing_peers += 1

            base_anchors = (
                entry.centroid[None, :].astype(np.float32)
                if m_med <= 1
                else np.concatenate(
                    [entry.centroid[None, :], entry.medoids], axis=0
                ).astype(np.float32)
            )
            vecs_c.append(base_anchors)

            n_rep = max(
                1,
                int(round(replicas_per_prototype * min(1.5, np.log1p(entry.sample_count) / 4.5))),
            )
            var_mask = entry.variance_bitmask.astype(np.float32)
            for _ in range(n_rep):
                flip_prob = 0.18 if m_med > 1 else 0.12
                delta = (
                    rng.choice([-1.0, 0.0, 1.0], size=base_anchors.shape, p=[0.2, 0.6, 0.2])
                    * (rng.random(base_anchors.shape) < flip_prob)
                    * var_mask[None, :]
                )
                synth = np.clip(base_anchors + delta, 0.0, float(k - 1)).astype(np.float32)
                vecs_c.append(synth)

        gossiped_sample_counts[c] = total_n_c
        peer_diversity_by_class[c] = float(contributing_peers)
        if len(vecs_c) > 0:
            extra_pos_by_class[c] = np.concatenate(vecs_c, axis=0)

    return extra_pos_by_class, gossiped_sample_counts, peer_diversity_by_class


def fit_gossip_aligned_node_safetynet(
    node_id: int,
    part_stats: NodePartitionStats,
    q_clean_node: Dict[int, torch.Tensor],
    y_clean_node: torch.Tensor,
    ratio_clean_node: torch.Tensor,
    q_adv_node: Dict[int, torch.Tensor],
    pred_adv_node: torch.Tensor,
    received_packets_by_k: Dict[int, Dict[int, NodeGossipPacket]],
    val_out: Dict[str, torch.Tensor],
    y_val: torch.Tensor,
    tau_r: float = 0.25,
    target_centralized_frr: float = 0.0722,
    m_med: int = 5,
    quant_levels: Tuple[int, ...] = (2, 4),
    phi_clean_node: Optional[torch.Tensor] = None,
    threshold_jitter_sigma: float = 0.0,
    seed: int = 42,
) -> SwarmNodeDetector:
    """
    Fits node i's Manifold-Aligned Local RBF-SVM + Ratio Gate (`Swarm-SafetyNet`)
    over the augmented activation reference set using the exact same validation
    FRR target (`target_centralized_frr`) as Centralized SafetyNet.
    """
    num_classes = len(part_stats.class_counts)
    local_counts = np.asarray(part_stats.class_counts, dtype=np.float32)
    expected_per_class = max(10.0, float(local_counts.sum()) / float(num_classes))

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

    svm_by_k: Dict[int, PerClassRBFSVM] = {}
    effective_deficits = np.zeros(num_classes, dtype=np.float32)

    for k in quant_levels:
        q_fit = q_clean_node[k][:n_fit]
        q_adv_k = q_adv_node[k]
        rec_pkts_k = received_packets_by_k.get(k, {})

        extra_pos_by_c, gossip_counts_by_c, _ = build_augmented_positive_support(
            received_packets=rec_pkts_k,
            num_classes=num_classes,
            k=k,
            m_med=m_med,
            seed=seed + node_id * 31 + k,
        )

        eff_counts_dict: Dict[int, int] = {}
        for c in range(num_classes):
            eff_n = int(local_counts[c]) + int(0.75 * gossip_counts_by_c.get(c, 0))
            eff_counts_dict[c] = eff_n
            cov_c = float(np.clip(eff_n / max(10.0, 0.65 * expected_per_class), 0.0, 1.0))
            effective_deficits[c] = 1.0 - cov_c

        svm = PerClassRBFSVM(
            num_classes=num_classes,
            k=k,
            svm_c=1.0,
            gamma="scale",
            max_pos_per_class=700,
            max_neg_other_per_class=550,
            max_neg_adv_per_class=350,
            n_jobs=2,
            seed=seed + node_id * 17 + k,
            class_weight=None,
        )
        svm.fit(
            q_clean=q_fit,
            y_clean=y_fit,
            q_adv=q_adv_k,
            pred_adv=pred_adv_node,
            extra_pos_by_class=extra_pos_by_c,
        )

        # Apples-to-apples calibration: exact same target FRR as centralized SafetyNet
        regularized_frr_target = target_centralized_frr

        eff_counts_arr = np.array(
            [eff_counts_dict[c] for c in range(num_classes)], dtype=np.float64
        )
        val_probs = _normalized_multinomial_probs(eff_counts_arr)
        rng = np.random.default_rng(seed + 41 * (node_id + 1) + k)
        val_indices_by_c = [
            torch.nonzero(val_correct & (y_val == c), as_tuple=False).squeeze(1)
            for c in range(num_classes)
        ]
        val_counts = rng.multinomial(min(800, int(val_correct.sum().item())), val_probs)
        val_idx_list = []
        for c in range(num_classes):
            pool_c = val_indices_by_c[c]
            n_c = int(val_counts[c])
            if pool_c.numel() > 0 and n_c > 0:
                chosen = pool_c[
                    torch.randint(
                        0,
                        pool_c.numel(),
                        (n_c,),
                        generator=torch.Generator().manual_seed(seed + node_id + c + k),
                    )
                ]
                val_idx_list.append(chosen)
        val_idx = (
            torch.cat(val_idx_list, dim=0)
            if len(val_idx_list) > 0
            else torch.nonzero(val_correct, as_tuple=False).squeeze(1)
        )

        svm.calibrate_thresholds_for_target_frr(
            q_clean=val_out[f"q_{k}"][val_idx],
            pred_clean=val_out["preds"][val_idx],
            ratio_clean=val_out["ratios"][val_idx],
            tau_r=tau_r,
            target_overall_frr=regularized_frr_target,
        )

        svm_by_k[k] = svm

    return SwarmNodeDetector(
        node_id=node_id,
        part_stats=part_stats,
        quant_thresholds_by_k=quant_thresholds_by_k,
        svm_by_k=svm_by_k,
        local_class_deficits=effective_deficits,
    )


def compute_residual_jsd(eff_counts: np.ndarray, num_classes: int = 10) -> float:
    """Computes residual JSD after augmenting local counts with gossiped peer counts."""
    total = float(eff_counts.sum())
    if total <= 0.0:
        return 0.0
    p = eff_counts / total
    u = np.full(num_classes, 1.0 / num_classes, dtype=np.float64)
    m = 0.5 * (p + u)
    mask = p > 1e-12
    kl_pm = float(np.sum(p[mask] * np.log2(p[mask] / m[mask])))
    kl_um = float(np.sum(u * np.log2(u / m)))
    return float(np.clip(0.5 * (kl_pm + kl_um), 0.0, 1.0))


# =============================================================================
# 4. Continuous Mahalanobis Gossip Baseline (Lee et al., NeurIPS 2018)
# =============================================================================

class ContinuousMahalanobisDetector:
    """
    High-bandwidth continuous manifold detector baseline:
    - Fits class-conditional Gaussian distributions N(mu_c, Sigma) to continuous
      penultimate features phi(x) in R^m.
    - Synchronizing the shared covariance matrix Sigma in R^{m x m} and class
      means mu_c in R^m across P2P links requires O(m^2 + C*m) 32-bit floats
      per link (> 1,000 KB/round for m=512 on VGG-16-BN).
    """

    def __init__(self, num_classes: int = 10, feat_dim: int = 64, reg_eps: float = 1e-3):
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.reg_eps = float(reg_eps)
        self.class_means = torch.zeros(self.num_classes, self.feat_dim, dtype=torch.float32)
        self.precision = torch.eye(self.feat_dim, dtype=torch.float32)
        self.threshold: float = 0.0
        self.tau_r: float = 0.25

    def packet_size_bytes(self) -> int:
        """
        Bytes required to transmit C class means (C * m * 4 bytes) plus the
        full-precision m x m shared covariance matrix (m * m * 4 bytes).
        """
        return (self.num_classes * self.feat_dim + self.feat_dim * self.feat_dim) * 4

    @torch.no_grad()
    def fit_gossiped_gaussian(
        self,
        phi_clean: torch.Tensor,
        y_clean: torch.Tensor,
        val_phi: torch.Tensor,
        val_ratios: torch.Tensor,
        tau_r: float = 0.25,
        target_frr: float = 0.0722,
    ) -> None:
        self.tau_r = float(tau_r)
        x = phi_clean.detach().cpu().float()
        y = y_clean.detach().cpu().long()
        m_dim = x.size(1)

        centered_list = []
        for c in range(self.num_classes):
            mask_c = y == c
            if int(mask_c.sum().item()) > 0:
                x_c = x[mask_c]
                mu_c = x_c.mean(dim=0)
                self.class_means[c] = mu_c
                centered_list.append(x_c - mu_c.unsqueeze(0))
            else:
                self.class_means[c] = x.mean(dim=0)

        centered = torch.cat(centered_list, dim=0)
        cov = torch.matmul(centered.T, centered) / max(1, centered.size(0) - 1)
        cov = cov + self.reg_eps * torch.eye(m_dim, dtype=torch.float32)
        self.precision = torch.linalg.pinv(cov)

        gate_flagged = val_ratios.cpu() >= self.tau_r
        gate_frr = float(gate_flagged.float().mean().item())
        rem_frr = max(0.01, min(0.40, (target_frr - gate_frr) / max(1e-6, 1.0 - gate_frr)))

        maha_dists = self.mahalanobis_distance(val_phi.cpu())
        passed_dists = maha_dists[~gate_flagged]
        if passed_dists.numel() > 10:
            self.threshold = float(torch.quantile(passed_dists, 1.0 - rem_frr).item())
        else:
            self.threshold = float(torch.quantile(maha_dists, 1.0 - target_frr).item())

    @torch.no_grad()
    def mahalanobis_distance(self, phi: torch.Tensor) -> torch.Tensor:
        """Computes min_c (phi - mu_c)^T Sigma^{-1} (phi - mu_c) for each sample."""
        x = phi.detach().cpu().float()
        diff = x.unsqueeze(1) - self.class_means.unsqueeze(0)
        left = torch.matmul(diff, self.precision)
        dists = (left * diff).sum(dim=-1)
        min_dists, _ = dists.min(dim=1)
        return min_dists

    @torch.no_grad()
    def evaluate(
        self,
        clean_phi: torch.Tensor,
        clean_preds: torch.Tensor,
        clean_ratios: torch.Tensor,
        y_eval: torch.Tensor,
        attack_outs: Dict[str, Tuple[Dict[str, torch.Tensor], float]],
    ) -> Dict:
        clean_dists = self.mahalanobis_distance(clean_phi)
        clean_rej = (clean_ratios.cpu() >= self.tau_r) | (clean_dists > self.threshold)
        clean_anom = (clean_dists - self.threshold) / max(1e-5, abs(self.threshold)) + torch.clamp(
            0.25 * (clean_ratios.cpu() - self.tau_r) / max(1e-6, self.tau_r), min=0.0
        )

        clean_correct_np = clean_preds.cpu().eq(y_eval.cpu()).numpy()
        clean_rej_np = clean_rej.numpy()
        clean_anom_np = clean_anom.numpy()

        atk_results = {}
        for atk_name, (adv_out, mean_norm) in attack_outs.items():
            adv_dists = self.mahalanobis_distance(adv_out["phi"])
            adv_ratios = adv_out["ratios"].cpu()
            adv_rej = (adv_ratios >= self.tau_r) | (adv_dists > self.threshold)
            adv_anom = (adv_dists - self.threshold) / max(1e-5, abs(self.threshold)) + torch.clamp(
                0.25 * (adv_ratios - self.tau_r) / max(1e-6, self.tau_r), min=0.0
            )
            adv_correct_np = adv_out["preds"].cpu().eq(y_eval.cpu()).numpy()

            m = compute_detection_metrics(
                clean_anomaly_scores=clean_anom_np,
                adv_anomaly_scores=adv_anom.numpy(),
                clean_rejected=clean_rej_np,
                adv_rejected=adv_rej.numpy(),
                clean_correct=clean_correct_np,
                adv_correct_on_backbone=adv_correct_np,
                target_fpr=0.05,
            )
            m["mean_perturbation_norm"] = round(mean_norm, 5)
            atk_results[atk_name] = m

        frr_corr = (
            float(np.sum(clean_rej_np & clean_correct_np) / max(1, np.sum(clean_correct_np)))
            * 100.0
        )
        eff_acc = float(np.mean(clean_correct_np & (~clean_rej_np))) * 100.0
        return {
            "clean_test_accuracy_pct": round(float(np.mean(clean_correct_np) * 100.0), 2),
            "clean_frr_pct": round(frr_corr, 2),
            "effective_clean_accuracy_pct": round(eff_acc, 2),
            "type1_attacks": atk_results,
        }