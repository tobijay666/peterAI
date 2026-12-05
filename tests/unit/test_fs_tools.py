import os
from pathlib import Path
from unittest.mock import patch, MagicMock
from tools.fs_tools import read_pdf

def test_read_pdf_success(tmp_path):
    pdf_file = tmp_path / "test.pdf"
    pdf_file.write_bytes(b"dummy pdf content")
    
    # We must patch pypdf.PdfReader
    with patch("pypdf.PdfReader") as mock_pdf_reader:
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Hello World PDF Content!"
        mock_instance = MagicMock()
        mock_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_instance
        
        # Override environment variables for path resolution
        with patch.dict(os.environ, {"FS_READ_ALLOWLIST": str(tmp_path)}):
            res = read_pdf(str(pdf_file))
            
    assert res.success is True
    assert "Hello World PDF Content!" in res.output

def test_read_pdf_not_exist(tmp_path):
    pdf_file = tmp_path / "non_existent.pdf"
    with patch.dict(os.environ, {"FS_READ_ALLOWLIST": str(tmp_path)}):
        res = read_pdf(str(pdf_file))
        
    assert res.success is False
    assert "does not exist" in res.error

def test_read_pdf_not_pdf_extension(tmp_path):
    text_file = tmp_path / "test.txt"
    text_file.write_text("Hello")
    with patch.dict(os.environ, {"FS_READ_ALLOWLIST": str(tmp_path)}):
        res = read_pdf(str(text_file))
        
    assert res.success is False
    assert "is not a .pdf file" in res.error


def test_read_pdf_truncation_and_empty_extraction(tmp_path, monkeypatch):
    import builtins
    import tools.fs_tools as fs_tools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_READ_ALLOWLIST", str(tmp_path))
    pdf_file = tmp_path / "long.pdf"
    pdf_file.write_bytes(b"pdf")

    with patch("pypdf.PdfReader") as mock_pdf_reader:
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "A" * 50
        mock_pdf_reader.return_value = MagicMock(pages=[mock_page])
        res = read_pdf(str(pdf_file), max_chars=10)
    assert res.success is True
    assert res.output.startswith("A" * 10)
    assert "Truncated at 10 chars" in res.output

    with patch("pypdf.PdfReader") as mock_pdf_reader:
        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""
        mock_pdf_reader.return_value = MagicMock(pages=[mock_page])
        res_empty = read_pdf(str(pdf_file))
    assert res_empty.success is True
    assert res_empty.output == "No text could be extracted from PDF."

    real_import = builtins.__import__

    def fail_pypdf(name, *args, **kwargs):
        if name == "pypdf":
            raise ImportError("no pypdf")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=fail_pypdf):
        res_imp = fs_tools.read_pdf(str(pdf_file))
    assert res_imp.success is False
    assert "pypdf is required" in res_imp.error


def test_list_directory_and_skips_sensitive(tmp_path, monkeypatch):
    import tools.fs_tools as fs_tools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_READ_ALLOWLIST", str(tmp_path))

    sub = tmp_path / "subdir"
    sub.mkdir()
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "cert.pem").write_text("CERT", encoding="utf-8")

    res = fs_tools.list_directory(str(tmp_path))
    assert res.success is True
    assert "DIR  subdir (0 bytes)" in res.output
    assert "FILE notes.txt (5 bytes)" in res.output
    assert ".env" not in res.output
    assert "cert.pem" not in res.output

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    res_empty = fs_tools.list_directory(str(empty_dir))
    assert res_empty.success is True
    assert res_empty.output == "Directory is empty."

    res_missing = fs_tools.list_directory(str(tmp_path / "does_not_exist"))
    assert res_missing.success is False
    assert "does not exist" in res_missing.error


def test_read_file_success_truncation_and_blocks(tmp_path, monkeypatch):
    import tools.fs_tools as fs_tools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_READ_ALLOWLIST", str(tmp_path))

    f = tmp_path / "sample.txt"
    f.write_text("0123456789abcdef", encoding="utf-8")

    res = fs_tools.read_file(str(f))
    assert res.success is True
    assert res.output == "0123456789abcdef"

    res_trunc = fs_tools.read_file(str(f), max_chars=5)
    assert res_trunc.success is True
    assert res_trunc.output.startswith("01234")
    assert "Truncated at 5 chars" in res_trunc.output

    res_missing = fs_tools.read_file(str(tmp_path / "missing.txt"))
    assert res_missing.success is False
    assert "does not exist" in res_missing.error

    secret = tmp_path / ".env"
    secret.write_text("API_KEY=123", encoding="utf-8")
    res_blocked = fs_tools.read_file(str(secret))
    assert res_blocked.success is False
    assert "strictly blocked" in res_blocked.error


def test_write_file_and_create_directory_boundaries(tmp_path, monkeypatch):
    import tools.fs_tools as fs_tools

    ws = tmp_path / "workspace"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fs_tools, "DEFAULT_WRITE_ROOT", ws)

    dir_res = fs_tools.create_directory(str(ws / "nested" / "sub"))
    assert dir_res.success is True
    assert (ws / "nested" / "sub").is_dir()

    write_res = fs_tools.write_file(str(ws / "nested" / "sub" / "out.txt"), "payload")
    assert write_res.success is True
    assert "7 characters" in write_res.output
    assert (ws / "nested" / "sub" / "out.txt").read_text(encoding="utf-8") == "payload"

    outside_write = fs_tools.write_file(str(tmp_path / "outside.txt"), "bad")
    assert outside_write.success is False
    assert "outside permitted workspace" in outside_write.error

    outside_dir = fs_tools.create_directory(str(tmp_path / "outside_dir"))
    assert outside_dir.success is False
    assert "outside permitted workspace" in outside_dir.error

    blocked_write = fs_tools.write_file(str(ws / "id_rsa"), "private")
    assert blocked_write.success is False
    assert "strictly blocked" in blocked_write.error


def test_search_files_filters_blocked_and_caps_at_100(tmp_path, monkeypatch):
    import tools.fs_tools as fs_tools

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FS_READ_ALLOWLIST", str(tmp_path))

    (tmp_path / "a.py").write_text("pass", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("pass", encoding="utf-8")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "secret.py").write_text("pass", encoding="utf-8")

    res = fs_tools.search_files(str(tmp_path), "*.py")
    assert res.success is True
    assert "a.py" in res.output
    assert "b.py" in res.output
    assert ".ssh" not in res.output

    res_none = fs_tools.search_files(str(tmp_path), "*.nonexistent")
    assert res_none.success is True
    assert res_none.output == "No matching files found."

    many_dir = tmp_path / "many"
    many_dir.mkdir()
    for i in range(105):
        (many_dir / f"f_{i:03d}.txt").write_text("x", encoding="utf-8")
    res_many = fs_tools.search_files(str(many_dir), "*.txt")
    assert res_many.success is True
    assert len(res_many.output.splitlines()) == 100


def test_is_path_blocked_patterns():
    import tools.fs_tools as fs_tools

    for sample in [".env", "keys/server.pem", "certs/app.key", "id_rsa", ".ssh/config", ".aws/credentials", ".azure/tok"]:
        assert fs_tools._is_path_blocked(Path(sample)) is True
    assert fs_tools._is_path_blocked(Path("normal/readme.md")) is False
