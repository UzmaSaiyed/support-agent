"""Step 13: safety checks on the deploy files. Offline, no Docker needed, so they run in CI.

These rules were checked by hand once during the deploy. As tests they stay true: a later
edit that publishes Postgres's port, copies .env into the image or commits a key fails CI
before it ever reaches the server.
"""
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def test_only_caddy_publishes_ports():
    published = {name for name, svc in SERVICES.items() if svc.get("ports")}
    assert published == {"caddy"}


@pytest.mark.parametrize("service", ["postgres", "redis", "mcp", "api"])
def test_internal_services_are_not_reachable_from_outside(service):
    svc = SERVICES[service]
    # `ports` publishes on the host; `network_mode: host` would skip Docker's network entirely.
    assert "ports" not in svc
    assert svc.get("network_mode") != "host"


def test_caddy_publishes_only_http_and_https():
    assert sorted(SERVICES["caddy"]["ports"]) == ["443:443", "80:80"]


def test_caddy_and_datastores_get_no_secrets_file():
    # Only our own code needs the API keys. Postgres gets its 3 variables, Caddy only the domain.
    for name in ("caddy", "postgres", "redis"):
        assert "env_file" not in SERVICES[name], name
    assert set(SERVICES["caddy"]["environment"]) == {"API_DOMAIN"}


def test_dockerignore_keeps_secrets_out_of_the_build():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for pattern in (".env", ".env.*", "*.pem", ".venv/", ".git/"):
        assert pattern in lines, pattern


def test_dockerfile_copies_no_env_file_and_bakes_in_no_secret():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert not re.search(r"^\s*COPY\s+\.\s", text, re.M), "COPY . would copy everything not ignored"
    for copy_args in re.findall(r"^\s*COPY\s+(.*)$", text, re.M):
        assert ".env" not in copy_args
    # No ENV/ARG that looks like a secret (they end up readable in `docker history`).
    assert not re.search(r"^\s*(ENV|ARG)\s+.*(KEY|SECRET|PASSWORD|TOKEN)", text, re.M | re.I)


def test_image_runs_as_non_root():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = re.findall(r"^\s*USER\s+(\S+)", text, re.M)
    assert users and users[-1] not in {"root", "0"}


# Shapes of real secrets. The fake values in .env.example files don't match these.
SECRET_PATTERNS = {
    "AWS access key": r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
    "Google API key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "Langfuse secret key": r"\bsk-lf-[0-9a-f]{8}-[0-9a-f]{4}-",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}


def _tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / line for line in out.splitlines()]


def test_no_secret_is_tracked_by_git():
    hits = []
    for path in _tracked_files():
        if path.suffix in {".png", ".jpg", ".gif", ".ico"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{path.relative_to(ROOT)}: {what}" for what, rx in SECRET_PATTERNS.items() if re.search(rx, text)]
    assert hits == []


def test_env_files_are_git_ignored():
    tracked = {p.relative_to(ROOT).as_posix() for p in _tracked_files()}
    assert ".env" not in tracked and "frontend/.env" not in tracked
    assert not any(name.endswith(".pem") for name in tracked)
