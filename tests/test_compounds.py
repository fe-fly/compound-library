"""Tests for compound library CLI."""

import csv
import os
import tempfile

import pytest

# Override DB path before importing compounds
_tmp_dir = tempfile.mkdtemp()
os.environ["COMPOUND_DB_PATH"] = os.path.join(_tmp_dir, "test_compounds.db")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compounds import main, get_connection


@pytest.fixture(autouse=True)
def fresh_db():
    """Wipe DB before each test."""
    db_path = os.environ["COMPOUND_DB_PATH"]
    if os.path.exists(db_path):
        os.remove(db_path)
    yield
    if os.path.exists(db_path):
        os.remove(db_path)


def _add_aspirin():
    """Helper to add aspirin."""
    rc = main(["add", "--smiles", "CC(=O)Oc1ccccc1C(=O)O", "--name", "aspirin", "--source", "pubchem"])
    assert rc == 0


def _add_benzene():
    rc = main(["add", "--smiles", "c1ccccc1", "--name", "benzene", "--source", "manual"])
    assert rc == 0


class TestAdd:
    def test_add_valid(self, capsys):
        _add_aspirin()
        out = capsys.readouterr().out
        assert "aspirin" in out.lower()
        assert "MW=" in out

    def test_add_invalid_smiles(self, capsys):
        rc = main(["add", "--smiles", "INVALID_SMILES", "--name", "bad"])
        assert rc == 1

    def test_add_populates_db(self):
        _add_aspirin()
        conn = get_connection()
        row = conn.execute("SELECT * FROM compounds WHERE name='aspirin'").fetchone()
        conn.close()
        assert row is not None
        assert row["mw"] > 100  # aspirin MW ~180
        assert row["canonical_smiles"] is not None


class TestList:
    def test_list_all(self, capsys):
        _add_aspirin()
        _add_benzene()
        rc = main(["list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" in out

    def test_list_filter_source(self, capsys):
        _add_aspirin()
        _add_benzene()
        capsys.readouterr()  # clear
        rc = main(["list", "--source", "pubchem"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" not in out

    def test_list_filter_tag(self, capsys):
        _add_aspirin()
        _add_benzene()
        main(["tag", "1", "--tag", "hit"])
        capsys.readouterr()  # clear
        rc = main(["list", "--tag", "hit"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" not in out

    def test_list_mw_range(self, capsys):
        _add_aspirin()
        _add_benzene()
        capsys.readouterr()  # clear
        # benzene MW ~78, aspirin ~180
        rc = main(["list", "--mw-min", "100"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" not in out

    def test_list_empty(self, capsys):
        rc = main(["list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "No compounds" in out


class TestSearch:
    def test_substructure_phenyl(self, capsys):
        _add_aspirin()
        _add_benzene()
        main(["add", "--smiles", "CCCC", "--name", "butane", "--source", "manual"])
        capsys.readouterr()  # clear
        rc = main(["search", "--smarts", "c1ccccc1"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" in out
        assert "butane" not in out

    def test_invalid_smarts(self, capsys):
        rc = main(["search", "--smarts", "[INVALID"])
        assert rc == 1


class TestTag:
    def test_tag_compound(self, capsys):
        _add_aspirin()
        rc = main(["tag", "1", "--tag", "hit"])
        assert rc == 0
        conn = get_connection()
        tags = conn.execute("SELECT tag FROM tags WHERE compound_id=1").fetchall()
        conn.close()
        assert any(t["tag"] == "hit" for t in tags)

    def test_tag_nonexistent(self, capsys):
        rc = main(["tag", "999", "--tag", "hit"])
        assert rc == 1


class TestAttachResult:
    def test_attach_docking(self, capsys):
        _add_aspirin()
        rc = main(["attach-result", "1", "--result-type", "docking", "--value", "-8.5"])
        assert rc == 0
        conn = get_connection()
        res = conn.execute("SELECT * FROM results WHERE compound_id=1").fetchone()
        conn.close()
        assert res["result_type"] == "docking"
        assert res["value"] == pytest.approx(-8.5)

    def test_attach_nonexistent(self, capsys):
        rc = main(["attach-result", "999", "--result-type", "docking", "--value", "-1.0"])
        assert rc == 1


class TestExport:
    def test_export_csv(self, tmp_path, capsys):
        _add_aspirin()
        _add_benzene()
        main(["tag", "1", "--tag", "hit"])
        main(["attach-result", "1", "--result-type", "docking", "--value", "-7.2"])
        outfile = str(tmp_path / "out.csv")
        rc = main(["export", "--format", "csv", "--output", outfile])
        assert rc == 0
        with open(outfile) as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == 2
        asp = [r for r in reader if r["name"] == "aspirin"][0]
        assert "hit" in asp["tags"]
        assert "docking" in asp["results"]

    def test_export_sdf(self, tmp_path, capsys):
        _add_aspirin()
        outfile = str(tmp_path / "out.sdf")
        rc = main(["export", "--format", "sdf", "--output", outfile])
        assert rc == 0
        assert os.path.exists(outfile)
        assert os.path.getsize(outfile) > 0


class TestRoundTrip:
    """Full add -> tag -> attach-result -> list -> search -> export round-trip."""

    def test_full_roundtrip(self, tmp_path, capsys):
        # Add compounds
        _add_aspirin()
        _add_benzene()

        # Tag
        main(["tag", "1", "--tag", "lead"])
        main(["tag", "2", "--tag", "fragment"])

        # Attach results
        main(["attach-result", "1", "--result-type", "docking", "--value", "-8.2"])
        main(["attach-result", "1", "--result-type", "fe", "--value", "-3.1"])

        # List by tag
        capsys.readouterr()
        main(["list", "--tag", "lead"])
        out = capsys.readouterr().out
        assert "aspirin" in out
        assert "benzene" not in out

        # Search
        main(["search", "--smarts", "C(=O)O"])
        out = capsys.readouterr().out
        assert "aspirin" in out

        # Export CSV
        csv_path = str(tmp_path / "roundtrip.csv")
        main(["export", "--format", "csv", "--output", csv_path])
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        asp = [r for r in rows if r["name"] == "aspirin"][0]
        assert "lead" in asp["tags"]
        assert "docking" in asp["results"]
        assert "fe" in asp["results"]
