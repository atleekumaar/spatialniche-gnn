"""Unit tests for SpatialNiche-GNN (runs strictly on CPU)."""

import torch

from src.analysis.interpretability import (
    compute_immune_evasion_index,
    rank_active_learning_spots,
    run_combinatorial_knockout,
    run_insilico_knockout,
)
from src.data.graph_builder import MultimodalFeatureProcessor
from src.data.streaming_loader import generate_synthetic_visium_pair
from src.models.spatial_niche_gnn import GATv2Layer, SpatialNicheModel
from src.utils import resolve_device


def test_cpu_enforcement_locally(monkeypatch):
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    device = resolve_device(local_cpu_only=True)
    assert device.type == "cpu"


def test_visium_knn_graph_connectivity():
    s1, s2 = generate_synthetic_visium_pair(seed=42)
    proc = MultimodalFeatureProcessor(gene_pca_dim=32, vision_pca_dim=32)
    g1, g2 = proc.fit_transform_pair(s1, s2, k=6)

    assert g1.num_nodes == s1.pos.shape[0]
    assert g1.num_edges == 6 * g1.num_nodes
    assert g1.edge_attr.shape == (g1.num_edges, 3)
    assert not torch.isnan(g1.x_gene).any()
    assert not torch.isnan(g2.x_img).any()


def test_gatv2_layer_shapes_and_attention():
    layer = GATv2Layer(in_dim=16, out_dim=8, heads=2, edge_dim=3, dropout=0.0)
    layer.eval()
    x = torch.randn(10, 16)
    src = torch.arange(10)
    dst = torch.roll(src, shifts=-1)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.rand(10, 3)

    out, attn = layer(x, edge_index, edge_attr)
    assert out.shape == (10, 16)
    assert attn.shape == (10,)
    assert torch.all((attn >= 0.0) & (attn <= 1.0))


def test_five_ablation_variants_forward_and_uncertainty():
    s1, s2 = generate_synthetic_visium_pair(seed=7)
    proc = MultimodalFeatureProcessor(gene_pca_dim=16, vision_pca_dim=16)
    _, g2 = proc.fit_transform_pair(s1, s2, k=6)

    for variant in ["mlp", "gcn", "gatv2_gene", "gatv2_img", "spatial_niche_gnn"]:
        model = SpatialNicheModel(
            variant=variant,
            gene_dim=16,
            img_dim=16,
            hidden_dim=32,
            num_layers=2,
            heads=4,
            edge_dim=3,
            num_classes=4,
        )
        logits, _ = model(g2)
        assert logits.shape == (g2.num_nodes, 4)

        probs, entropy, _ = model.predict_with_uncertainty(g2, mc_samples=3)
        assert probs.shape == (g2.num_nodes, 4)
        assert entropy.shape == (g2.num_nodes,)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(g2.num_nodes), atol=1e-4)


def test_insilico_knockout_pipeline():
    s1, s2 = generate_synthetic_visium_pair(seed=11)
    proc = MultimodalFeatureProcessor(gene_pca_dim=16, vision_pca_dim=16)
    _, g2 = proc.fit_transform_pair(s1, s2, k=6)

    model = SpatialNicheModel(
        variant="spatial_niche_gnn",
        gene_dim=16,
        img_dim=16,
        hidden_dim=32,
        num_layers=2,
        heads=4,
    )
    ko = run_insilico_knockout(
        model,
        proc,
        g2,
        target_genes=["POSTN", "SPP1", "COL1A1"],
        control_genes=["ACTB", "GAPDH"],
        device=torch.device("cpu"),
    )
    assert 0.0 <= ko["baseline_invasive_prob"] <= 1.0
    assert 0.0 <= ko["target_ko_invasive_prob"] <= 1.0
    assert 0.0 <= ko["control_ko_invasive_prob"] <= 1.0


def test_immune_evasion_combinatorial_and_active_learning():
    s1, s2 = generate_synthetic_visium_pair(seed=13)
    proc = MultimodalFeatureProcessor(gene_pca_dim=16, vision_pca_dim=16)
    _, g2 = proc.fit_transform_pair(s1, s2, k=6)
    model = SpatialNicheModel(
        variant="spatial_niche_gnn",
        gene_dim=16,
        img_dim=16,
        hidden_dim=32,
        num_layers=2,
        heads=4,
    )
    probs, entropy, _ = model.predict_with_uncertainty(g2, mc_samples=3)
    y_pred = probs.argmax(dim=-1).numpy()

    evasion = compute_immune_evasion_index(g2, y_pred)
    assert 0.0 <= evasion["immune_exclusion_rate"] <= 1.0

    combo = run_combinatorial_knockout(
        model, proc, g2, [["POSTN", "TGFB1"], ["SPP1", "CCL2"]], device=torch.device("cpu")
    )
    assert len(combo) == 2

    al = rank_active_learning_spots(entropy.numpy(), g2.y.numpy(), top_k=20)
    assert al["top_k"] == 20
    assert al["acquisition_enrichment_fold"] >= 0.0


def test_causal_invariance_regularizer_and_sota_baselines():
    from src.models.causal_regularizer import CausalInvarianceRegularizer
    from src.models.sota_baselines import build_sota_baseline

    s1, s2 = generate_synthetic_visium_pair(seed=19)
    proc = MultimodalFeatureProcessor(gene_pca_dim=16, vision_pca_dim=16)
    g1, g2 = proc.fit_transform_pair(s1, s2, k=6)

    model = SpatialNicheModel(
        variant="spatial_niche_gnn",
        gene_dim=16,
        img_dim=16,
        hidden_dim=32,
        num_layers=2,
        heads=4,
    )
    reg = CausalInvarianceRegularizer()
    logits, attn = model(g1)
    loss = reg(model, g1, logits, attn)
    assert loss.ndim == 0 and torch.isfinite(loss)

    for sota_name in ("stagate", "graphst", "spagcn"):
        sota = build_sota_baseline(sota_name, gene_dim=16, img_dim=16, hidden_dim=32, num_classes=4)
        s_logits, _ = sota(g2)
        aux = sota.compute_aux_loss(g1)
        assert s_logits.shape == (g2.num_nodes, 4)
        assert aux.ndim == 0 and torch.isfinite(aux)
        probs, ent, _ = sota.predict_with_uncertainty(g2, mc_samples=2)
        assert probs.shape == (g2.num_nodes, 4)
        assert ent.shape == (g2.num_nodes,)
