
import hashlib
import http.server
import re
import subprocess
import sys
import threading

import pytest

import download_models
import exp_misc
import run_all
from conftest import has_weight


def run(root, *args, timeout=600):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=root, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout



def test_every_step_points_to_a_real_script(root):
    for script, *args in (cmd for cmd, _, _ in run_all.STEPS.values()):
        assert (root / "experiments" / script).exists(), script
        if script == "exp_misc.py":
            assert args[0] in exp_misc.PARTS


def test_missing_intermediate_files_are_reported_before_running(tmp_path):
    assert run_all.missing_prerequisites(["bm3d"], tmp_path)          # needs den_bm3d.npy
    assert run_all.missing_prerequisites(["plots"], tmp_path)         # needs enh_low.npy
    assert run_all.missing_prerequisites(["denoise", "bm3d"], tmp_path) == []
    (tmp_path / "den_bm3d.npy").touch()
    assert run_all.missing_prerequisites(["bm3d"], tmp_path) == []


def test_run_all_lists_its_steps(root):
    out = run(root, "experiments/run_all.py", "--list")
    assert all(step in out for step in run_all.STEPS)


def test_download_manifest_is_well_formed():
    for name, (url, dest, digest, size_mb, licence, use) in download_models.FILES.items():
        assert url.startswith("https://"), name
        assert re.fullmatch(r"[0-9a-f]{64}", digest), name
        assert dest.split("/")[0] in ("weights", "third_party"), name
    assert set(download_models.LIGHT) <= set(download_models.FILES)
    assert round(sum(f[3] for f in download_models.FILES.values())) == 570          # README: about 570 MB
    assert round(sum(download_models.FILES[n][3] for n in download_models.LIGHT)) == 5   # --light: about 5 MB


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "file.bin"
    p.write_bytes(b"x" * 3_000_000)
    assert download_models.sha256(p) == hashlib.sha256(p.read_bytes()).hexdigest()


DATA = bytes(range(256)) * 4000        # about 1 MB served by the local test server


class _Handler(http.server.BaseHTTPRequestHandler):
    honour_range = True                 # False: behave like a server that ignores Range
    cut_after = None                    # close the connection after this many bytes of the body

    def do_GET(self):
        rng = self.headers.get("Range") if self.honour_range else None
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        if start >= len(DATA):
            self.send_response(416)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[:self.cut_after] if self.cut_after else body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.honour_range, _Handler.cut_after = True, None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file.bin"
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("honour_range", [True, False])
def test_download_resumes_a_partial_file(server, tmp_path, honour_range):
    _Handler.honour_range = honour_range
    part = tmp_path / "file.bin.part"
    part.write_bytes(DATA[:300_000])
    download_models.download(server, part)
    assert part.read_bytes() == DATA


def test_download_of_a_complete_part_is_a_no_op(server, tmp_path):
    part = tmp_path / "file.bin.part"
    part.write_bytes(DATA)                                   # the server answers 416
    download_models.download(server, part)
    assert part.read_bytes() == DATA


def test_download_reports_a_connection_that_closes_early_and_keeps_the_bytes(server, tmp_path):
    _Handler.cut_after = 100_000
    part = tmp_path / "file.bin.part"
    with pytest.raises(OSError):
        download_models.download(server, part)
    assert part.read_bytes() == DATA[:100_000]               # kept, so that the next run resumes
    _Handler.cut_after = None
    download_models.download(server, part)
    assert part.read_bytes() == DATA


def test_fetch_resumes_checks_and_installs_the_file(server, tmp_path, monkeypatch, capsys):
    digest = hashlib.sha256(DATA).hexdigest()
    monkeypatch.setattr(download_models, "ROOT", tmp_path)
    monkeypatch.setitem(download_models.FILES, "test", (server, "weights/file.bin", digest, 1, "test", "test"))
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "file.bin.part").write_bytes(DATA[:500_000])
    assert download_models.fetch("test")
    assert "resume" in capsys.readouterr().out
    assert (tmp_path / "weights" / "file.bin").read_bytes() == DATA
    assert not (tmp_path / "weights" / "file.bin.part").exists()
    assert download_models.fetch("test")                    # second run: already there
    assert "ok" in capsys.readouterr().out


def test_fetch_deletes_a_resumed_part_whose_checksum_is_wrong(server, tmp_path, monkeypatch):
    digest = hashlib.sha256(DATA).hexdigest()
    monkeypatch.setattr(download_models, "ROOT", tmp_path)
    monkeypatch.setitem(download_models.FILES, "test", (server, "weights/file.bin", digest, 1, "test", "test"))
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "file.bin.part").write_bytes(b"\0" * 500_000)   # not the start of DATA
    assert not download_models.fetch("test")
    assert not (tmp_path / "weights" / "file.bin.part").exists()           # the next run starts afresh
    assert not (tmp_path / "weights" / "file.bin").exists()
    assert download_models.fetch("test")


def test_speaker_script_can_be_exported(root, tmp_path):
    pytest.importorskip("pptx")
    out = tmp_path / "SCRIPT.md"
    run(root, "scripts/export_speaker_notes.py", "--out", out)
    text = out.read_text(encoding="utf-8")
    assert text.count("\n## Slide ") == 53


def test_demo1_reproduces_the_live_demo_slide(root, tmp_path):
    out = run(root, "demos/demo1_classical.py", "--out", tmp_path)
    assert (tmp_path / "demo1_results.png").exists()
    # slide 18 and the README: noisy 20.59 / 0.301, Gaussian 27.34 / 0.638, median 5x5 26.32 / 0.611
    for row in [("Noisy input", "20.59", "0.301"), ("Gaussian, sigma=1.0 px", "27.34", "0.638"),
                ("Median 5x5", "26.32", "0.611")]:
        assert re.search(r"\s+".join(map(re.escape, row)), out), row


@pytest.mark.skipif(not has_weight("dncnn_25.pth"), reason="weights not downloaded")
def test_demo2_reproduces_the_readme_numbers(root, tmp_path):
    out25 = run(root, "demos/demo2_restoration.py", "--out", tmp_path)
    for value in ("27.34", "29.92", "30.33"):        # Gaussian, BM3D, DnCNN at sigma = 25
        assert value in out25
    out50 = run(root, "demos/demo2_restoration.py", "--sigma", "50", "--out", tmp_path)
    for value in ("15.20", "27.79", "17.49"):        # noisy, BM3D, DnCNN-25 at sigma = 50
        assert value in out50
    assert (tmp_path / "demo2_sigma25.png").exists() and (tmp_path / "demo2_sigma50.png").exists()
