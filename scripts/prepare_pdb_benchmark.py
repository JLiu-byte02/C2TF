#!/usr/bin/env python
"""Prepare standardized 0-based JSONL benchmarks and TR0 similarity audit for PDB_test (n=116)."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decode import CANONICAL_PAIRS  # noqa: E402


def parse_bpseq(path: Path) -> Tuple[str, List[List[int]], List[List[int]]]:
    """Return (sequence, canonical_eligible_pairs, all_non_self_pairs) in 0-based order."""
    seq_chars: List[str] = []
    idx_map: Dict[int, int] = {}
    raw_pairs: List[Tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        pos1 = int(parts[0])
        base = parts[1].upper().replace("T", "U")
        mate1 = int(parts[2])
        idx0 = len(seq_chars)
        idx_map[pos1] = idx0
        seq_chars.append(base)
        if mate1 > 0:
            raw_pairs.append((pos1, mate1))

    seq = "".join(seq_chars)
    seen_all = set()
    all_pairs: List[List[int]] = []
    canon_pairs: List[List[int]] = []
    for p1, m1 in raw_pairs:
        if p1 not in idx_map or m1 not in idx_map:
            continue
        i, j = idx_map[p1], idx_map[m1]
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen_all:
            continue
        seen_all.add((a, b))
        all_pairs.append([a, b])
        if (b - a) >= 4 and (seq[a], seq[b]) in CANONICAL_PAIRS:
            canon_pairs.append([a, b])
    all_pairs.sort()
    canon_pairs.sort()
    return seq, canon_pairs, all_pairs


def max_identity_against_tr0(seq: str, tr0_seqs: List[str]) -> float:
    L = len(seq)
    best = 0.0
    sm = SequenceMatcher(None, seq, "")
    for t in tr0_seqs:
        Lt = len(t)
        if min(L, Lt) / max(L, Lt) < best:
            continue
        sm.set_seq2(t)
        if sm.quick_ratio() <= best:
            continue
        r = sm.ratio()
        if r > best:
            best = r
    return float(best)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--tr0-path", required=True)
    ap.add_argument("--out-canonical", required=True)
    ap.add_argument("--out-all-pairs", required=True)
    ap.add_argument("--out-sim-json", required=True)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    bpseqs = sorted(raw_dir.glob("*.bpseq"))
    if not bpseqs:
        raise FileNotFoundError(f"No .bpseq files found in {raw_dir}")

    tr0_seqs: List[str] = []
    with gzip.open(args.tr0_path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                tr0_seqs.append(json.loads(ln)["sequence"])

    canon_records: List[dict] = []
    all_records: List[dict] = []
    sim_map: Dict[str, float] = {}
    n_total_3d, n_total_canon = 0, 0
    for p in bpseqs:
        rid = p.stem
        seq, canon_prs, all_prs = parse_bpseq(p)
        n_total_3d += len(all_prs)
        n_total_canon += len(canon_prs)
        sim = max_identity_against_tr0(seq, tr0_seqs)
        sim_map[rid] = sim
        base = {
            "id": rid,
            "sequence": seq,
            "length": len(seq),
            "split": "PDB_test",
            "family": "PDB_crystal",
            "source_id": rid,
            "tr0_max_ident": round(sim, 6),
        }
        canon_records.append({**base, "pairs": canon_prs})
        all_records.append({**base, "pairs": all_prs})

    for out_p, recs in [(Path(args.out_canonical), canon_records), (Path(args.out_all_pairs), all_records)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_p, "wt", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    sim_p = Path(args.out_sim_json)
    sim_p.parent.mkdir(parents=True, exist_ok=True)
    sim_p.write_text(json.dumps(sim_map, indent=2) + "\n", encoding="utf-8")

    n_ood = sum(1 for v in sim_map.values() if v < 0.80)
    print(
        f"PDB_TEST_PREPARED count={len(canon_records)} total_3d_pairs={n_total_3d} "
        f"canonical_pairs={n_total_canon} noncanonical_or_short={n_total_3d - n_total_canon} "
        f"tr0_ident_lt_0.80={n_ood}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
