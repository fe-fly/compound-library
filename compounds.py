#!/usr/bin/env python
"""Compound library management CLI with SQLite storage and RDKit integration."""

import argparse
import csv
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors

DEFAULT_DB_PATH = os.path.expanduser("~/.fly/compound_library.db")


def get_db_path():
    """Return DB path, allowing override via environment variable for testing."""
    return os.environ.get("COMPOUND_DB_PATH", DEFAULT_DB_PATH)


def get_connection(db_path=None):
    """Get a SQLite connection and ensure schema exists."""
    if db_path is None:
        db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    _init_schema(conn)
    return conn


def _init_schema(conn):
    """Create tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS compounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            smiles TEXT NOT NULL,
            canonical_smiles TEXT NOT NULL,
            name TEXT,
            source TEXT,
            mw REAL,
            logp REAL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            compound_id INTEGER NOT NULL,
            tag TEXT NOT NULL,
            FOREIGN KEY (compound_id) REFERENCES compounds(id) ON DELETE CASCADE,
            UNIQUE(compound_id, tag)
        );
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            compound_id INTEGER NOT NULL,
            result_type TEXT NOT NULL,
            value REAL,
            metadata TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (compound_id) REFERENCES compounds(id) ON DELETE CASCADE
        );
    """)
    conn.commit()


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_add(args):
    """Register a new compound."""
    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None:
        print(f"Error: invalid SMILES '{args.smiles}'", file=sys.stderr)
        return 1

    canonical = Chem.MolToSmiles(mol)
    mw = round(Descriptors.ExactMolWt(mol), 4)
    logp = round(Descriptors.MolLogP(mol), 4)
    now = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO compounds (smiles, canonical_smiles, name, source, mw, logp, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (args.smiles, canonical, args.name, args.source, mw, logp, now),
    )
    conn.commit()
    cid = cur.lastrowid

    # Auto-add tags if provided
    if getattr(args, "tags", None):
        for tag in args.tags:
            conn.execute(
                "INSERT OR IGNORE INTO tags (compound_id, tag) VALUES (?, ?)",
                (cid, tag),
            )
        conn.commit()

    conn.close()
    print(f"Added compound {cid}: {args.name or canonical} (MW={mw}, LogP={logp})")
    return 0


def cmd_list(args):
    """List compounds with optional filters."""
    conn = get_connection()
    query = "SELECT DISTINCT c.* FROM compounds c"
    joins = []
    wheres = []
    params = []

    if args.tag:
        joins.append("JOIN tags t ON t.compound_id = c.id")
        wheres.append("t.tag = ?")
        params.append(args.tag)

    if args.source:
        wheres.append("c.source = ?")
        params.append(args.source)

    if args.mw_min is not None:
        wheres.append("c.mw >= ?")
        params.append(args.mw_min)

    if args.mw_max is not None:
        wheres.append("c.mw <= ?")
        params.append(args.mw_max)

    if joins:
        query += " " + " ".join(joins)
    if wheres:
        query += " WHERE " + " AND ".join(wheres)
    query += " ORDER BY c.id"

    rows = conn.execute(query, params).fetchall()
    conn.close()

    if not rows:
        print("No compounds found.")
        return 0

    print(f"{'ID':>4}  {'Name':<20} {'Source':<12} {'MW':>10} {'LogP':>7}  SMILES")
    print("-" * 80)
    for r in rows:
        name = r["name"] or "-"
        source = r["source"] or "-"
        print(f"{r['id']:>4}  {name:<20} {source:<12} {r['mw']:>10.2f} {r['logp']:>7.2f}  {r['canonical_smiles']}")
    return 0


def cmd_search(args):
    """Substructure search using SMARTS."""
    pattern = Chem.MolFromSmarts(args.smarts)
    if pattern is None:
        print(f"Error: invalid SMARTS '{args.smarts}'", file=sys.stderr)
        return 1

    conn = get_connection()
    rows = conn.execute("SELECT * FROM compounds ORDER BY id").fetchall()
    conn.close()

    hits = []
    for r in rows:
        mol = Chem.MolFromSmiles(r["canonical_smiles"])
        if mol and mol.HasSubstructMatch(pattern):
            hits.append(r)

    if not hits:
        print("No matches found.")
        return 0

    print(f"Found {len(hits)} match(es):")
    print(f"{'ID':>4}  {'Name':<20} {'Source':<12} {'MW':>10} {'LogP':>7}  SMILES")
    print("-" * 80)
    for r in hits:
        name = r["name"] or "-"
        source = r["source"] or "-"
        print(f"{r['id']:>4}  {name:<20} {source:<12} {r['mw']:>10.2f} {r['logp']:>7.2f}  {r['canonical_smiles']}")
    return 0


def cmd_tag(args):
    """Add a tag to a compound."""
    conn = get_connection()
    row = conn.execute("SELECT id FROM compounds WHERE id = ?", (args.compound_id,)).fetchone()
    if not row:
        print(f"Error: compound {args.compound_id} not found", file=sys.stderr)
        conn.close()
        return 1

    conn.execute(
        "INSERT OR IGNORE INTO tags (compound_id, tag) VALUES (?, ?)",
        (args.compound_id, args.tag),
    )
    conn.commit()
    conn.close()
    print(f"Tagged compound {args.compound_id} with '{args.tag}'")
    return 0


def cmd_attach_result(args):
    """Attach a docking score or FE result to a compound."""
    conn = get_connection()
    row = conn.execute("SELECT id FROM compounds WHERE id = ?", (args.compound_id,)).fetchone()
    if not row:
        print(f"Error: compound {args.compound_id} not found", file=sys.stderr)
        conn.close()
        return 1

    now = datetime.now(timezone.utc).isoformat()
    metadata = args.metadata if args.metadata else None
    conn.execute(
        "INSERT INTO results (compound_id, result_type, value, metadata, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (args.compound_id, args.result_type, args.value, metadata, now),
    )
    conn.commit()
    conn.close()
    print(f"Attached {args.result_type}={args.value} to compound {args.compound_id}")
    return 0


def cmd_export(args):
    """Export compounds to CSV or SDF."""
    conn = get_connection()
    rows = conn.execute("SELECT * FROM compounds ORDER BY id").fetchall()

    # Gather tags per compound
    tag_rows = conn.execute("SELECT compound_id, tag FROM tags").fetchall()
    tags_map = {}
    for tr in tag_rows:
        tags_map.setdefault(tr["compound_id"], []).append(tr["tag"])

    # Gather results per compound
    result_rows = conn.execute("SELECT compound_id, result_type, value FROM results").fetchall()
    results_map = {}
    for rr in result_rows:
        results_map.setdefault(rr["compound_id"], []).append(
            f"{rr['result_type']}={rr['value']}"
        )

    conn.close()

    if not rows:
        print("No compounds to export.")
        return 0

    fmt = args.format.lower()
    output = args.output

    if fmt == "csv":
        return _export_csv(rows, tags_map, results_map, output)
    elif fmt == "sdf":
        return _export_sdf(rows, tags_map, results_map, output)
    else:
        print(f"Error: unsupported format '{fmt}'", file=sys.stderr)
        return 1


def _export_csv(rows, tags_map, results_map, output):
    """Write compounds to CSV."""
    fh = open(output, "w", newline="") if output else sys.stdout
    writer = csv.writer(fh)
    writer.writerow(["id", "smiles", "canonical_smiles", "name", "source", "mw", "logp", "tags", "results", "created_at"])
    for r in rows:
        tags_str = ";".join(tags_map.get(r["id"], []))
        results_str = ";".join(results_map.get(r["id"], []))
        writer.writerow([
            r["id"], r["smiles"], r["canonical_smiles"], r["name"],
            r["source"], r["mw"], r["logp"], tags_str, results_str, r["created_at"],
        ])
    if output:
        fh.close()
        print(f"Exported {len(rows)} compound(s) to {output}")
    return 0


def _export_sdf(rows, tags_map, results_map, output):
    """Write compounds to SDF."""
    writer = Chem.SDWriter(output if output else "/dev/stdout")
    for r in rows:
        mol = Chem.MolFromSmiles(r["canonical_smiles"])
        if mol is None:
            continue
        mol.SetProp("_Name", r["name"] or str(r["id"]))
        mol.SetProp("ID", str(r["id"]))
        mol.SetProp("Source", r["source"] or "")
        mol.SetProp("MW", str(r["mw"]))
        mol.SetProp("LogP", str(r["logp"]))
        tags_str = ";".join(tags_map.get(r["id"], []))
        if tags_str:
            mol.SetProp("Tags", tags_str)
        results_str = ";".join(results_map.get(r["id"], []))
        if results_str:
            mol.SetProp("Results", results_str)
        writer.write(mol)
    writer.close()
    if output:
        print(f"Exported {len(rows)} compound(s) to {output}")
    return 0


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser():
    """Build the argparse parser."""
    parser = argparse.ArgumentParser(
        prog="compounds",
        description="Compound library management CLI (SQLite + RDKit)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # add
    p_add = sub.add_parser("add", help="Register a new compound")
    p_add.add_argument("--smiles", required=True, help="SMILES string")
    p_add.add_argument("--name", help="Compound name")
    p_add.add_argument("--source", help="Source (e.g. pubchem, zinc)")
    p_add.add_argument("--tags", nargs="*", help="Optional tags to apply")

    # list
    p_list = sub.add_parser("list", help="List compounds")
    p_list.add_argument("--tag", help="Filter by tag")
    p_list.add_argument("--source", help="Filter by source")
    p_list.add_argument("--mw-min", type=float, default=None, help="Min molecular weight")
    p_list.add_argument("--mw-max", type=float, default=None, help="Max molecular weight")

    # search
    p_search = sub.add_parser("search", help="Substructure search (SMARTS)")
    p_search.add_argument("--smarts", required=True, help="SMARTS pattern")

    # tag
    p_tag = sub.add_parser("tag", help="Tag a compound")
    p_tag.add_argument("compound_id", type=int, help="Compound ID")
    p_tag.add_argument("--tag", required=True, help="Tag to add")

    # attach-result
    p_res = sub.add_parser("attach-result", help="Attach a result to a compound")
    p_res.add_argument("compound_id", type=int, help="Compound ID")
    p_res.add_argument("--result-type", required=True, help="Result type (e.g. docking, fe)")
    p_res.add_argument("--value", type=float, required=True, help="Numeric value")
    p_res.add_argument("--metadata", help="Optional JSON metadata")

    # export
    p_export = sub.add_parser("export", help="Export compounds to CSV or SDF")
    p_export.add_argument("--format", required=True, choices=["csv", "sdf"], help="Output format")
    p_export.add_argument("--output", help="Output file path (stdout if omitted)")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "add": cmd_add,
        "list": cmd_list,
        "search": cmd_search,
        "tag": cmd_tag,
        "attach-result": cmd_attach_result,
        "export": cmd_export,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
