"""Discrete topology-only specialization. Run from the repository root."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path("src").resolve()))
from af4_flow.categorical import build_source, fit_priors
from af4_flow.categorical_pipeline import _pairs, _train_predictor, stage_seed, thread_budget
from af4_flow.config import file_hash, load_config, write_json
from af4_flow.data import load_dataset
from af4_flow.flows import GraphFlow, encode, flow_losses, sample
from af4_flow.pipeline import seed_everything
from af4_flow.poc_metrics import synthetic_scores


def binary_data(path):
    data = load_dataset(path)
    # A singleton node class is constant. Edge labels are exactly the adjacency.
    return SimpleNamespace(
        graphs=data.graphs, edges=data.graphs, profiles=data.profiles, splits=data.splits,
        nodes=[np.zeros(len(a), dtype=np.int64) for a in data.graphs],
        node_vocab=[0], edge_vocab=[0, 1], metadata={"molecular": False},
    )


def fit(data, cfg, dest):
    train = data.splits["train"]
    opt = cfg["training"]
    seed, batch_size = opt["seed"], opt["batch_size"]
    digest = file_hash(cfg["dataset"]["path"])
    predictor, _, _, _ = _train_predictor(cfg, data, train, digest, "cpu")
    priors = fit_priors([data.nodes[i] for i in train], [data.edges[i] for i in train],
                        1, 2, profiles=[data.profiles[i] for i in train])
    seed_everything(stage_seed(seed, 20))
    model = GraphFlow(1, 2, hidden=cfg["model"]["hidden"], layers=cfg["model"]["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=opt["learning_rate"])
    rng = np.random.default_rng(stage_seed(seed, 21))
    history = []
    for epoch in range(opt["epochs"]):
        order, total = rng.permutation(train), 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                s = stage_seed(seed, 12, epoch, int(i))
                src, dst, d, audit, _ = _pairs(data, i, cfg, predictor, priors, s, "cpu")
                assert audit["alignment"]["transport"] == "GW"
                gen = torch.Generator().manual_seed(stage_seed(s, 3))
                node, pair = flow_losses(model, src, dst, d, float(rng.random()), "discrete", gen)
                if node.item() != 0.0 or not torch.isfinite(pair):
                    raise ValueError("Expected constant nodes and finite pair loss")
                (pair / len(batch)).backward()
                total += pair.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
        history.append(total / len(train))
        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f"{epoch+1} epochs, pair cross-entropy {history[-1]:.6f}", flush=True)
    bank = [torch.from_numpy(data.graphs[i].sum(1, dtype=np.int64)) for i in train]
    torch.save(dict(model=model.state_dict(), predictor=predictor.state_dict(), priors=priors,
                    degrees=bank, config=cfg, dataset_sha256=digest, losses=history), dest / "best.pt")
    return model.eval(), predictor, priors, bank


@torch.no_grad()
def generate(model, predictor, priors, bank, cfg):
    sampling = cfg["generation"]
    count, steps, seed = sampling["count"], sampling["steps"], sampling["seed"]
    generated, sources, degrees = [], [], []
    for i in range(count):
        rng = np.random.default_rng(stage_seed(seed, i, 30))
        d = rng.permutation(bank[int(rng.integers(len(bank)))].numpy())
        tensor = torch.tensor(d, dtype=torch.float32)
        x, a, _ = build_source(d, predictor(tensor).numpy(), priors, cfg, stage_seed(seed, i, 31))
        initial = encode(x, a, 1, 2, "cpu")
        gen = torch.Generator().manual_seed(stage_seed(seed, i, 32))
        (y, b), calls = sample(model, initial, tensor, steps, "discrete", "categorical", gen)
        assert calls == steps and np.array_equal(a.sum(1), d) and not y.any()
        assert np.array_equal(b, b.T) and not b.diagonal().any() and np.isin(b, [0, 1]).all()
        generated.append((y, b))
        sources.append((x, a))
        degrees.append(d)
    return generated, sources, degrees


def run(name):
    cfg = load_config("configs/poc/base.yaml")
    cfg["dataset"] = load_config(f"configs/datasets/{name}.yaml")["dataset"]
    cfg["training"].update(batch_size=8, learning_rate=1e-3, device="cpu")
    cfg["categorical"].update(flow="discrete", variant="A1", cpu_threads=1)
    cfg["generation"].update(method="categorical", count=200)
    cfg["alignment"].update(alpha=1., beta=1., gamma=0., tolerance=1e-8)
    cfg["source"].update(temperature=0.1, sparse_af4=True)
    dest = Path("outputs/discrete_manuscript") / name
    data = binary_data(cfg["dataset"]["path"])
    with thread_budget(cfg):
        dest.mkdir(parents=True, exist_ok=False)
        trained = fit(data, cfg, dest)
        gen, src, degrees = generate(*trained, cfg)
        scores = synthetic_scores((gen, src), degrees, data, data.splits["train"], data.splits["val"])
    n = np.array(list(map(len, degrees)))
    pad = lambda rows: np.stack([np.pad(a, (0, int(n.max()) - len(a))) for a in rows])
    file = dest / "samples.npz"
    np.savez_compressed(file, num_nodes=n, degrees=pad(degrees),
                        adjacency=pad([a for _, a in gen]), source_adjacency=pad([a for _, a in src]))
    copies = sum(np.array_equal(a, b) for (_, a), (_, b) in zip(src, gen))
    result = dict(dataset=name, reference_split="val", generated=scores[0], source_only=scores[1],
                  flow="discrete", variant="A1", seed=cfg["training"]["seed"],
                  epochs=cfg["training"]["epochs"], steps=cfg["generation"]["steps"],
                  exact_source_copies=copies, topology_source_copies=copies,
                  checkpoint_sha256=file_hash(dest / "best.pt"), samples_sha256=file_hash(file),
                  dataset_sha256=file_hash(cfg["dataset"]["path"]))
    write_json(dest / "metrics_val.json", result)
    print(dest / "metrics_val.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("community_small", "ego_small"), required=True)
    run(parser.parse_args().dataset)
