from reports.audit import check_links, check_manifests, digest


def test_study_checks_and_catches_edits(tmp_path):
    z = tmp_path / "zoom"
    z.mkdir()
    t = z / "data.bin"
    t.write_bytes(bytes(range(10)))
    expected = f"{digest(t)}  data.bin\n"
    (z / "CHECK.sha256").write_text(expected)
    assert not check_manifests(z)
    t.write_bytes(b"changed")
    assert any("mismatch" in x for x in check_manifests(z))
    t.unlink()
    assert any("missing" in x for x in check_manifests(z))


def test_external_inputs_are_an_explicit_list(tmp_path):
    z = tmp_path / "zoom"
    z.mkdir()
    line = "0" * 64 + "  tmp/clauses/bert/model\n"
    f = z / "CLAUSES_NIKO.sha256"
    f.write_text(line)
    assert not check_manifests(z)
    assert check_manifests(z, downloads=True)
    f.write_text(line.replace("bert/", "other/"))
    assert check_manifests(z)
    f.write_text(line.replace("bert/", "bert/../"))
    assert check_manifests(z)
    f.write_text(line.replace("tmp/clauses/bert/", "../../"))
    assert any("outside" in x for x in check_manifests(z))
    f.write_text("invalid\n")
    assert any("invalid" in x for x in check_manifests(z))


def test_link_check_local_paths(tmp_path):
    z = tmp_path / "zoom"
    z.mkdir()
    (z / "evidence").mkdir()
    guide = z / "evidence" / "guide.md"
    guide.write_text(
        "# The goal?\n\n## A · Measure this\n\n## A · Measure this\n\n"
        "~~~\n[not a link](bad.md)\n~~~\n\n"
        "[remote](https://example.org/ref#topic)\n[up](../r.md)\n"
    )
    note = z / "r.md"
    note.write_text(
        "[one](evidence/guide.md#the-goal)\n[second](evidence/guide.md#a--measure-this-1)\n"
    )
    assert not check_links(z)
    note.write_text("[bad leg](evidence/guide.md#unrelated)\n[bad file](b.md)")
    errors = check_links(z)
    assert len(errors) == 2 and "heading" in errors[0] and "target" in errors[1]


def test_public_inventory_uses_only_exact_approved_results(tmp_path):
    import pytest

    from reports.publication import NAME, build

    root = tmp_path / "zoom"
    results = root / "results"
    results.mkdir(parents=True)
    file = results / "scores.csv"
    file.write_text("method,n\nfirst,1\n")
    h = digest(file)
    manifest = root / "M.sha256"
    rel = "results/scores.csv"
    manifest.write_text(f"{h}  {rel}\n")
    keep = tmp_path / "included"
    omit = tmp_path / "excluded"
    keep.write_text("M.sha256\n")
    entry = f"{rel}\tPer-item evaluation records\t{file.stat().st_size}\t{h}\n"
    omit.write_text("path\treason\tsize\tsha256\n" + entry)
    target = root / NAME
    assert build(root, keep, omit, target) == 1
    assert not check_manifests(root, downloads=True)
    file.unlink()
    assert not check_manifests(root)
    assert any("missing" in s for s in check_manifests(root, downloads=True))
    file.write_text("incorrect")
    assert check_manifests(root)
    file.unlink()
    original = target.read_text()
    for illegal in ("src/version.py", "results/../src/version.py", "/results/x"):
        target.write_text(original.replace(rel, illegal))
        assert check_manifests(root)
    target.write_text(original + entry)
    assert check_manifests(root)
    target.write_text(original.replace(h, "0" * 64))
    assert check_manifests(root)
    target.write_text(original)
    keep.write_text(f"M.sha256\n{rel}\n")
    with pytest.raises(ValueError):
        build(root, keep, omit, target)
