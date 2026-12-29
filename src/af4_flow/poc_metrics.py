"""Paired POC metrics. The held-out population is supplied explicitly."""
from __future__ import annotations

from collections import Counter
from importlib.metadata import version
import math

import networkx as nx
import numpy as np

from .categorical_evaluation import score_groups
from .categorical_molecules import _chemistry, decode_graph
from .evaluation import gaussian_mmd2
from .orbits import orbit_means


def synthetic_scores(groups, conditions, data, train_ids, reference_ids):
    """Reuse the categorical evaluation's degree and clustering histograms."""
    results = score_groups(groups, conditions, data, train_ids, reference_ids)
    reference = np.stack([orbit_means(data.graphs[i]) for i in reference_ids])
    for group, result in zip(groups, results):
        features = np.stack([orbit_means(e != 0) for _, e in group])
        result["orbit_mmd2"] = gaussian_mmd2(features, reference, bandwidth=30.0)
        result["orbit_bandwidth"] = 30.0
        result["orbit_descriptor"] = "15 connected induced orbits, 2–4 vertices, mean per node"
        for key in ("degree", "clustering", "spectral", "orbit"):
            result[key + "_mmd"] = math.sqrt(result[key + "_mmd2"])
        result["avg_mmd"] = sum(result[k + "_mmd"] for k in ("degree", "clustering", "spectral")) / 3
    return results


def molecule_rows(group, data):
    """One audit row per raw attempt. Never fragment, repair, or retry a draw."""
    Chem, rdBase = _chemistry()
    rows = []
    with rdBase.BlockLogs():
        for i, (nodes, edges) in enumerate(group):
            status, mol = decode_graph(Chem, nodes, edges, data.node_vocab, data.edge_vocab)
            row = dict(sample=i, status=status, smiles="", radical=False, field_mismatch=False)
            rows.append(row)
            if mol is None:
                continue
            row["field_mismatch"] = status == "field_mismatch"
            if len(Chem.GetMolFrags(mol)) != 1:
                row["status"] = "disconnected"
                continue
            try:
                smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                if not smiles or Chem.MolFromSmiles(smiles) is None:
                    row["status"] = "smiles_failure"
                    continue
            except (RuntimeError, ValueError):
                row["status"] = "smiles_failure"
                continue
            radical = any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
            row.update(smiles=smiles, radical=radical, status="valid")
    return rows


def valid_smiles(rows):
    return [row["smiles"] for row in rows if row["status"] == "valid"]


def molecular_fractions(rows, train_smiles):
    if not rows:
        raise ValueError("Expected at least one molecular draw")
    valid = valid_smiles(rows)
    unique = set(valid)
    novel = unique.difference(train_smiles)
    failures = Counter(r["status"] for r in rows if r["status"] != "valid")
    radicals = sum(r["radical"] for r in rows)
    return dict(
        generated_count=len(rows),
        valid_count=len(valid),
        unique_count=len(unique),
        novel_count=len(novel),
        invalid_reasons=dict(failures),
        validity=len(valid) / len(rows),
        radical_free_validity=(len(valid) - radicals) / len(rows),
        uniqueness=len(unique) / len(valid) if valid else None,
        novelty=len(novel) / len(unique) if unique else None,
        valid_radical_count=radicals,
        valid_without_radicals_count=len(valid) - radicals,
        field_mismatch_count=sum(r["field_mismatch"] for r in rows),
    )


def molecular_backends():
    try:
        from eden.graph import vectorize
        from fcd_torch import FCD
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError(
            'Install POC dependencies with python -m pip install -e ".[poc]"'
        ) from exc
    return Chem, vectorize, FCD


def _nspdk_batch(smiles, Chem, vectorize):
    # Integer labels avoid Python's randomized string hashing inside EDeN.
    # Bond IDs occupy a separate range and preserve the aromatic category.
    graphs = []
    for value in smiles:
        mol = Chem.MolFromSmiles(value)
        graph = nx.Graph()
        for atom in mol.GetAtoms():
            graph.add_node(atom.GetIdx(), label=atom.GetAtomicNum())
        for bond in mol.GetBonds():
            graph.add_edge(
                bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), label=128 + int(bond.GetBondType())
            )
        graphs.append(graph)
    features = vectorize(graphs, complexity=4, discrete=True, nbits=16)
    if features.shape[0] != len(smiles):
        raise ValueError("NSPDK feature extraction lost samples")
    return np.asarray(features.sum(axis=0)).ravel()


def _nspdk_mean(smiles, Chem, vectorize):
    # A full ZINC reference has 24,887 graphs. Stream sparse feature
    # batches and weight every molecule equally, including duplicates.
    total = sum(_nspdk_batch(smiles[i : i + 512], Chem, vectorize)
                for i in range(0, len(smiles), 512))
    return total / len(smiles)


def distribution_scores(populations, reference):
    """Linear-kernel NSPDK MMD² and raw FCD. Retain duplicate valid draws."""
    if len(reference) < 2:
        raise ValueError("FCD needs at least two reference molecules")
    Chem, vectorize, FCD = molecular_backends()
    ref_mean = _nspdk_mean(reference, Chem, vectorize)
    fcd = FCD(device="cpu", n_jobs=1, batch_size=64, canonize=False)
    pref = fcd.precalc(reference)
    scores = []
    for values in populations:
        result = dict(nspdk_mmd2=None, fcd=None)
        if values:
            difference = _nspdk_mean(values, Chem, vectorize) - ref_mean
            result["nspdk_mmd2"] = float(difference @ difference)
        else:
            result["nspdk_unavailable"] = "No valid molecules"
        if len(values) >= 2:
            distance = float(fcd(gen=values, pref=pref))
            if not math.isfinite(distance) or distance < -1e-5:
                raise ArithmeticError(f"Invalid FCD value {distance}")
            result["fcd"] = max(0.0, distance)
        else:
            result["fcd_unavailable"] = "FCD needs at least two valid molecules"
        scores.append(result)
    return scores


def molecular_scores(groups, data, train_ids, reference_ids):
    def decode_known(ids):
        rows = molecule_rows(((data.nodes[i], data.edges[i]) for i in ids), data)
        values = valid_smiles(rows)
        if len(values) != len(ids):
            raise ValueError("Every training and reference molecule must decode successfully")
        return values

    train = set(decode_known(train_ids))
    reference = decode_known(reference_ids)
    audits = [molecule_rows(group, data) for group in groups]
    populations = [valid_smiles(rows) for rows in audits]
    # Descriptive sensitivity check. Preserve draw order, choose no molecules
    # by score, and keep the full valid populations for the primary results.
    matched = min(map(len, populations))
    extra = [values[:matched] for values in populations if len(values) > matched]
    distances = distribution_scores(populations + extra, reference)
    scores = distances[: len(populations)]
    supplementary = iter(distances[len(populations) :])
    for values, result in zip(populations, scores):
        equal_size = result.copy() if len(values) == matched else next(supplementary)
        result["matched_valid"] = dict(count=matched, **equal_size)
    for rows, result in zip(audits, scores):
        result.update(molecular_fractions(rows, train))
        result.update(
            train_count=len(train_ids),
            train_unique_count=len(train),
            reference_count=len(reference),
            nspdk="EDeN discrete complexity 4, 16 bits, atomic number and bond type, linear MMD²",
            fcd_model="ChemNet v0.13",
            rdkit_version=_chemistry()[1].rdkitVersion,
            eden_version=version("eden-kernel"),
            fcd_version=version("fcd-torch"),
        )
    return scores, audits
