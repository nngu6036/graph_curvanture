"""Verified SMILES inputs and raw, stereochemistry-free molecular round trips."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import json
import pickletools
from urllib.request import urlopen

import numpy as np

from . import molecules as gdss
from .data import check_splits


BONDS = ["none", "single", "double", "triple", "aromatic"]
UNKNOWN = ["*", 0, 0]
# The two files pinned in LRGB graphgps/loader/dataset/peptides_functional.py.
# SHA-256 computed after checking the two published LRGB MD5 values.
PEPTIDES = {
    "peptide_multi_class_dataset.csv.gz": (
        "ol2v01usvaxbsr8",
        "e314f7dfb1ac46ef83fe5f5aa4fe502ad4527da633b64e6b997cb0c452511de3",
    ),
    "splits_random_stratified_peptide.pickle": (
        "j4zcnx2eipuo0xz",
        "4573079852cce8867ad2d734c5dd22d77538bbe9f628223a8d4b3b531f6fffd0",
    ),
}


def _verified_peptides(path: Path, filename: str, download: bool) -> str:
    token, expected = PEPTIDES[filename]
    url = f"https://www.dropbox.com/s/{token}/{filename}?dl=1"
    cached = path.is_file()
    if cached:
        payload = path.read_bytes()
    elif download:
        with urlopen(url, timeout=120) as response:
            payload = response.read(2_000_000)
    else:
        raise FileNotFoundError(f"Missing {path}. Supply the verified LRGB files or use --download")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected the original LRGB file at {url}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(payload)
    return expected


def _read_peptide_splits(path: Path, count: int) -> dict[str, np.ndarray]:
    """Extract only the three little-endian int64 buffers. Never execute pickle."""
    splits = {}
    key = None
    for opcode, arg, _ in pickletools.genops(path.read_bytes()):
        if opcode.name == "SHORT_BINUNICODE" and arg in ("train", "val", "test"):
            key = arg
        elif opcode.name in ("BINBYTES", "SHORT_BINBYTES") and len(arg) > 1:
            if key is None or key in splits or len(arg) % 8:
                raise ValueError("Unexpected LRGB split array layout")
            splits[key] = np.frombuffer(arg, dtype="<i8").copy()
            key = None
    check_splits(splits, count)
    return splits


def _read_table(cfg, path, download):
    if cfg["name"] == "peptides":
        raw, index = PEPTIDES.keys()
        idx_path = path.with_name(index)
        digest = _verified_peptides(path, raw, download)
        idx_digest = _verified_peptides(idx_path, index, download)
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            smiles = [row["smiles"].strip() for row in csv.DictReader(handle)]
        splits = _read_peptide_splits(idx_path, len(smiles))
        origin = {
            "upstream_source": "LRGB/Peptides-func",
            "split_origin": "LRGB stratified",
            "smiles_column": "smiles",
        }
    else:
        stem, column = gdss.SOURCES[cfg["name"]]
        idx_path = path.with_name(f"valid_idx_{stem}.json")
        digest = gdss._ensure_file(path, f"{stem}.csv", download)
        idx_digest = gdss._ensure_file(idx_path, idx_path.name, download)
        with path.open(encoding="utf-8", newline="") as handle:
            smiles = [row[column].strip() for row in csv.DictReader(handle)]
        splits = json.loads(idx_path.read_text(encoding="utf-8"))
        if stem == "qm9":
            splits = splits["valid_idxs"]
        origin = {
            "upstream_source": f"GDSS/{stem}",
            "gdss_revision": gdss.REVISION,
            "smiles_column": column,
            "split_origin": "GDSS test rows, seeded random validation",
        }
    origin.update(
        input_sha256=digest,
        source=str(path.resolve()),
        raw_count=len(smiles),
        split_file=str(idx_path.resolve()),
        split_file_sha256=idx_digest,
    )
    return smiles, splits, origin


def _chemistry():
    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        raise ImportError(
            'Install molecular dependencies with python -m pip install -e ".[molecules]"'
        ) from exc
    return Chem, rdBase


def _encode(mol):
    atoms = [(a.GetSymbol(), a.GetFormalCharge(), a.GetTotalNumHs()) for a in mol.GetAtoms()]
    bonds = []
    for bond in mol.GetBonds():
        u, v = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        bonds.append((u, v, BONDS.index(str(bond.GetBondType()).lower())))
    return atoms, sorted(bonds)


def _decode(Chem, atoms, bonds):
    """Rebuild one raw graph and keep the sanitized molecule for downstream scoring."""
    try:
        rw = Chem.RWMol()
        for symbol, charge, attached_h in atoms:
            if symbol == "*" or attached_h < 0:
                return "decode_failure", None
            atom = Chem.Atom(symbol)
            atom.SetFormalCharge(int(charge))
            atom.SetNumExplicitHs(int(attached_h))
            atom.SetNoImplicit(True)
            rw.AddAtom(atom)
        for i, j, k in bonds:
            if not 0 < k < len(BONDS):
                return "decode_failure", None
            rw.AddBond(i, j, getattr(Chem.BondType, BONDS[k].upper()))
            if BONDS[k] == "aromatic":
                rw.GetAtomWithIdx(i).SetIsAromatic(True)
                rw.GetAtomWithIdx(j).SetIsAromatic(True)
        result = rw.GetMol()
    except (RuntimeError, ValueError, OverflowError, TypeError):
        return "decode_failure", None
    try:
        Chem.SanitizeMol(result)
    except (RuntimeError, ValueError):
        return "sanitization_failure", None
    if _encode(result) != (atoms, bonds):
        return "field_mismatch", result
    return "consistent", result


def _round_trip(Chem, atoms, bonds, reference=None):
    """Classify one attempt. Sanitization can itself change charge or aromaticity."""
    status, result = _decode(Chem, atoms, bonds)
    if status != "consistent":
        return status
    if reference is not None and Chem.MolToSmiles(result) != Chem.MolToSmiles(reference):
        return "identity_mismatch"
    return "consistent"


def decode_graph(Chem, x, e, node_vocab, edge_vocab):
    """Decode one categorical prediction using its checkpoint vocabulary."""
    x, e = np.asarray(x), np.asarray(e)
    if (
        x.ndim != 1
        or not x.size
        or e.shape != (x.size, x.size)
        or x.dtype.kind not in "iu"
        or e.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() >= len(node_vocab)
        or e.min() < 0
        or e.max() >= len(edge_vocab)
        or not np.array_equal(e, e.T)
        or e.diagonal().any()
    ):
        return "decode_failure", None
    atoms = [tuple(node_vocab[i]) for i in x]
    bonds = [
        (int(i), int(j), BONDS.index(edge_vocab[e[i, j]]))
        for i, j in zip(*np.nonzero(np.triu(e, 1)))
    ]
    return _decode(Chem, atoms, bonds)


def molecular_metrics(nodes, edges, node_vocab, edge_vocab) -> dict:
    """Count all raw attempts, including disconnected outputs. No chemical repairs."""
    if len(nodes) != len(edges) or not len(nodes):
        raise ValueError("Expected a nonempty set of paired molecular samples")
    Chem, rdBase = _chemistry()
    counts = Counter()
    with rdBase.BlockLogs():
        for x, e in zip(nodes, edges):
            status, _ = decode_graph(Chem, x, e, node_vocab, edge_vocab)
            counts[status] += 1
    total = len(nodes)
    sanitized = total - counts["decode_failure"] - counts["sanitization_failure"]
    return {
        "sample_count": total,
        "decode_failures": counts["decode_failure"],
        "sanitization_failures": counts["sanitization_failure"],
        "sanitization_successes": sanitized,
        "sanitized_fraction": sanitized / total,
        "field_mismatches": counts["field_mismatch"],
        "field_consistent_fraction": counts["consistent"] / total,
        "rdkit_version": rdBase.rdkitVersion,
    }


def read_molecules(cfg, path: Path, download: bool):
    """Preserve raw row order, audit the projection and defer vocabulary fitting."""
    Chem, rdBase = _chemistry()
    smiles, indices, info = _read_table(cfg, path, download)
    classes, records, singleton, audits = {}, [], [], []
    removed_fragments = []
    raw_split = (
        {int(i): k for k, ids in indices.items() for i in ids} if isinstance(indices, dict) else {}
    )
    for row, value in enumerate(smiles):
        try:
            mol = Chem.MolFromSmiles(value) if value else None
            if mol is None:
                raise ValueError("missing or invalid SMILES")
            if mol.GetNumAtoms() != mol.GetNumHeavyAtoms():
                before = len(Chem.GetMolFrags(mol))
                mol = Chem.RemoveAllHs(mol)
                after = len(Chem.GetMolFrags(mol))
                if before != after:
                    removed_fragments.append(
                        {"source_row": row, "raw_fragments": before, "heavy_fragments": after}
                    )
            Chem.RemoveStereochemistry(mol)
            n = mol.GetNumAtoms()
            if n == 1 and cfg["name"] == "qm9":
                singleton.append(row)
                continue
            if (
                not cfg.get("min_nodes", 2) <= n <= cfg.get("max_nodes", 65535)
                or not mol.GetNumBonds()
            ):
                raise ValueError(f"unsupported size {n} or edgeless graph")
            connected = len(Chem.GetMolFrags(mol)) == 1
            atoms, bonds = _encode(mol)
            audit = _round_trip(Chem, atoms, bonds, reference=mol)
            if audit != "consistent":
                audits.append({"source_row": row, "reason": audit})
            codes = np.array(
                [classes.setdefault(atom, len(classes)) for atom in atoms], dtype=np.int32
            )
            records.append((row, codes, np.array(bonds, dtype=np.int32), connected))
        except (ValueError, RuntimeError) as exc:
            split = raw_split.get(row, "GDSS")
            raise ValueError(
                f"Unsupported {cfg['name']} {split} zero-based row {row}: {exc}"
            ) from exc
    if len(records) != cfg["count"]:
        raise ValueError(f"Expected {cfg['count']} retained graphs, found {len(records)}")
    rows = np.array([record[0] for record in records], dtype=np.int64)
    splits = (
        indices
        if cfg["name"] == "peptides"
        else gdss._split_rows(
            rows, len(smiles), indices, cfg["split_seed"], cfg["validation_count"]
        )
    )
    row_split = {int(rows[i]): split for split, ids in splits.items() for i in ids}
    for audit in audits + removed_fragments:
        audit["split"] = row_split[audit["source_row"]]
    known = set()
    for i in splits["train"]:
        if records[i][3]:
            known.update(records[i][1].tolist())
    ordered = sorted(atom for atom, code in classes.items() if code in known)
    vocab = [list(atom) for atom in ordered] + [UNKNOWN]
    remap = np.full(len(classes), len(ordered), dtype=np.int32)
    for i, atom in enumerate(ordered):
        remap[classes[atom]] = i
    raw_types = list(classes)
    unknown = []
    connected_unknowns = Counter()
    for row, codes, _, connected in records:
        mapped = remap[codes]
        for j in np.flatnonzero(mapped == len(ordered)):
            unknown.append(
                {
                    "source_row": row,
                    "node": int(j),
                    "label": list(raw_types[codes[j]]),
                    "split": row_split[row],
                }
            )
            if connected:
                connected_unknowns[row_split[row]] += 1
        codes[:] = mapped
    unknowns = Counter(a["split"] for a in unknown)
    info.update(
        rdkit_version=rdBase.rdkitVersion,
        excluded_singleton_rows=singleton,
        projection="heavy atom (element, formal charge, total H), bond type, no stereo",
        projection_failures=audits,
        unknown_node_id=len(ordered),
        unknown_atoms=unknown,
        removed_hydrogen_fragments=removed_fragments,
        unknown_counts={k: unknowns[k] for k in splits},
        connected_unknown_counts={k: connected_unknowns[k] for k in splits},
    )
    return records, splits, vocab, BONDS, info
