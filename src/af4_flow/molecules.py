"""Import the pinned GDSS QM9 and ZINC250k tables as heavy-atom topologies."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np


REVISION = "24cc490e0c5b39cbd265fda33ab2bc8b528d4454"
BASE_URL = f"https://raw.githubusercontent.com/harryjo97/GDSS/{REVISION}/data"
SOURCES = {"qm9": ("qm9", "SMILES1"), "zinc": ("zinc250k", "smiles")}
# The index files refer to the row order of these exact CSVs.
SHA256 = {
    "qm9.csv": "b7d055641f34c2803d0461806af46d263ebc6dec879bf0766657b1d3efd7ff8f",
    "valid_idx_qm9.json": "889fd232a33d8a2c00f057c807b119e72abd5baa48f6fab93e8d8b7a79340f4d",
    "zinc250k.csv": "8dfc7f364bdd0c6f89d9dbaf9d1812f58d5f8b55dac9b970b26bbe597e5115f2",
    "valid_idx_zinc250k.json": "cf1af3a8588c947493ff0a2b60178db6726e9a4dbb445235b149cd3bbe6831df",
}


def _ensure_file(path: Path, filename: str, download: bool) -> str:
    """Verify both cached and downloaded data, allowing Git's Windows line endings."""
    cached = path.is_file()
    if cached:
        content = path.read_bytes()
    elif download:
        print(f"Fetching {filename} from GDSS", file=sys.stderr, flush=True)
        with urlopen(f"{BASE_URL}/{filename}", timeout=120) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Supply the GDSS CSV and index JSON or use --download")
    if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected GDSS {filename} at {REVISION}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
    return hashlib.sha256(content).hexdigest()


def _split_rows(rows: np.ndarray, raw_count: int, test_rows: list, seed: int,
                validation_count: int) -> dict[str, np.ndarray]:
    """Map zero-based GDSS test rows to graph positions after removing singletons."""
    # QM9 IDs are zero-padded decimal strings, ZINC IDs are integers.
    if not isinstance(test_rows, list) or not test_rows or any(
        type(i) is not int and not (isinstance(i, str) and i.isdecimal()) for i in test_rows
    ):
        raise ValueError("Expected a list of zero-based GDSS test row IDs")
    ids = np.asarray(test_rows, dtype=np.int64)
    if np.any(ids < 0) or np.any(ids >= raw_count) or len(np.unique(ids)) != len(ids):
        raise ValueError("GDSS test rows must be distinct and within the CSV")
    positions = np.full(raw_count, -1, dtype=np.int64)
    positions[rows] = np.arange(len(rows))
    test = positions[ids]
    if np.any(test < 0):
        raise ValueError("An excluded molecule belongs to the GDSS test set")
    pool = np.setdiff1d(np.arange(len(rows)), test, assume_unique=True)
    if not 0 < validation_count < len(pool):
        raise ValueError("validation_count must leave nonempty train and validation sets")
    val = np.random.default_rng(seed).permutation(pool)[:validation_count]
    return {"train": np.setdiff1d(pool, val, assume_unique=True), "val": val, "test": test}


def read_molecules(cfg: dict, path: Path, *, download: bool = False):
    """Read one graph per compatible CSV row, retaining order and multiplicity."""
    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        raise ImportError('Molecular preparation requires RDKit. Run python -m pip install -e ".[molecules]"') from exc

    stem, column = SOURCES[cfg["name"]]
    indices = path.with_name(f"valid_idx_{stem}.json")
    csv_hash = _ensure_file(path, f"{stem}.csv", download)
    index_hash = _ensure_file(indices, indices.name, download)
    test_rows = json.loads(indices.read_text(encoding="utf-8"))
    if stem == "qm9":
        test_rows = test_rows["valid_idxs"]

    graphs, retained, singletons = [], [], []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_id, record in enumerate(reader):
            smiles = record[column].strip()
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None:
                raise ValueError(f"Invalid SMILES in {path}, zero-based row {row_id}")
            if mol.GetNumAtoms() != mol.GetNumHeavyAtoms():
                mol = Chem.RemoveAllHs(mol)
            n = mol.GetNumAtoms()
            if n == 1:
                singletons.append(row_id)
                continue
            if not cfg["min_nodes"] <= n <= cfg["max_nodes"] or len(Chem.GetMolFrags(mol)) != 1:
                raise ValueError(f"Unexpected size or disconnected molecule in {path}, zero-based row {row_id}")
            # Every bond contributes one undirected edge, regardless of order.
            graphs.append(Chem.GetAdjacencyMatrix(mol, useBO=False).astype(np.uint8))
            retained.append(row_id)
            if (row_id + 1) % 50000 == 0:
                print(f"{stem}: read {row_id + 1:,} molecules", file=sys.stderr, flush=True)
    if len(graphs) != cfg["count"]:
        raise ValueError(f"Expected {cfg['count']} usable graphs, found {len(graphs)}")
    rows = np.asarray(retained, dtype=np.int64)
    raw_count = len(rows) + len(singletons)
    splits = _split_rows(rows, raw_count, test_rows, cfg["split_seed"], cfg["validation_count"])
    sizes = {name: len(ids) for name, ids in splits.items()}
    print(f"{stem}: {len(graphs):,} graphs, {len(singletons)} singletons excluded, "
          f"splits {sizes}. Computing exact AF4...", file=sys.stderr, flush=True)
    provenance = {
        "upstream_source": f"GDSS/{stem}", "gdss_revision": REVISION,
        "source": str(path.resolve()), "input_sha256": csv_hash,
        "test_indices_file": str(indices.resolve()), "test_indices_sha256": index_hash,
        "smiles_column": column, "rdkit_version": rdBase.rdkitVersion,
        "preprocessing": "heavy atoms only, binary undirected bonds, no atom/bond labels, exclude singletons",
        "raw_count": raw_count, "graph_count": len(rows), "excluded_singleton_rows": singletons,
        "row_mapping": "source_rows[graph_index] is the zero-based CSV data row (header excluded)",
        "split_origin": "GDSS test rows, seeded NumPy permutation of remaining rows for validation",
        "split_sizes": sizes,
    }
    return graphs, splits, rows, provenance
