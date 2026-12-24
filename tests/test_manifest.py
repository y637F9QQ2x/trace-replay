"""plugin.json and the repository files must satisfy the Binary Ninja extension rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from trace_replay import __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]


@pytest.fixture(scope="module")
def manifest() -> dict:
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, f"missing key {key}"
        value = manifest[key]
        assert isinstance(value, kind) and not isinstance(value, bool), f"{key} has type {type(value).__name__}"
    assert set(manifest) == set(REQUIRED), "unexpected keys in plugin.json"


def test_metadata_version_api_and_type(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper", "ui"] and set(manifest["type"]) <= ALLOWED_TYPES


def test_version(manifest):
    assert VERSION_RE.fullmatch(manifest["version"])
    assert manifest["version"] == "1.0.6" == __version__


def test_name(manifest):
    name = manifest["name"]
    assert name == "Tenet Trace Explorer"
    assert 0 < len(name) <= 64 and name.strip() == name
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in name.lower(), f"the name must not contain {word!r}"


def test_descriptions(manifest):
    description = manifest["description"]
    assert description == "Explore Tenet execution traces: timeline, registers, memory and accesses"
    assert 0 < len(description) <= 80 and "\n" not in description
    long = manifest["longdescription"]
    for phrase in (
        "Load Trace...",
        "Tenet Trace",
        "Step Over",
        "Next Execution Here",
        "Next Access to Address...",
        "Set Trace Base...",
        "`mr=`",
        "x86, x86-64, ARM",
        "not affiliated with the Tenet project",
        "Tenet, by Markus Gaasedelen (MIT), created this trace format.",
        "uses none of its code",
    ):
        assert phrase in long, phrase
    # Shown by the Extension Manager instead of the README (whose relative links would break there).
    assert len(long) >= 100 and "\n## Features\n" in long and "\n## Usage\n" in long
    assert "](" not in long, "no Markdown links in the Extension Manager text"


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == PLATFORMS
    assert all(text == "Install via the Extension Manager (Plugins > Manage Extensions)." for text in instructions.values())


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_license_matches_the_license_file(manifest):
    assert set(manifest["license"]) == {"name", "text"}
    assert manifest["license"]["name"] == "MIT"
    on_disk = _read("LICENSE")
    assert "\r" not in on_disk, "LICENSE must use LF line endings"
    assert manifest["license"]["text"] == on_disk
    assert on_disk.startswith("MIT License\n\nCopyright (c) 2026 Kazuma Matsumoto\n\nPermission is hereby granted")
    assert on_disk.rstrip().endswith("OTHER DEALINGS IN THE\nSOFTWARE.")


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("\ufeff") and raw.endswith("\n") and "\r" not in raw
    json.loads(raw)


def test_repository_layout():
    for name in (
        "plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", ".gitattributes", "pyproject.toml",
        ".github/workflows/ci.yml", ".github/workflows/release.yml",
    ):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "sidebar.py", "core/__init__.py"):
        assert os.path.isfile(os.path.join(ROOT, "trace_replay", name)), name


def test_line_endings_are_normalized_by_git():
    assert _read(".gitattributes").split() == ["*", "text=auto", "eol=lf"]


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_tool_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text
    assert 'include = ["trace_replay/core/*"]' in text and "fail_under = 90" in text and "branch = true" in text


def test_workflows():
    ci = _read(".github/workflows/ci.yml")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci.lower()  # cancelled macOS runners turned CI red
    release = _read(".github/workflows/release.yml")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release


def test_readme_documents_commands_settings_and_credits():
    readme = _read("README.md")
    from trace_replay import plugin

    for _, name, *_ in plugin.COMMANDS:
        assert name.split("\\", 1)[1] in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`{key}`" in readme and properties["title"] in readme, key
    for credit in ("gaasedelen/tenet", "redthing1/binja_traceflow", "redthing1/binja_rewind", "0vercl0k/wtf",
                   "synacktiv/frinet", "pull/20", "626"):
        assert credit in readme, credit
    flat = " ".join(readme.split())  # the prose is wrapped: compare with single spaces
    for licensed in ("(gaasedelen/tenet, MIT)", "(redthing1/binja_traceflow, no license stated)",
                     "(redthing1/binja_rewind, no license stated)", "(0vercl0k/wtf, MIT)", "(synacktiv/frinet, MIT)"):
        assert licensed in flat, licensed
    assert "No code from these projects is used; this implementation follows the public Tenet trace format " \
           "documentation." in flat
    assert "\n## Prior art\n" in readme
    assert "is not affiliated with or endorsed by the Tenet project, Markus Gaasedelen, Synacktiv, Axel Souchet, " \
           "redthing1 or Vector 35" in flat
    for author in ("Markus Gaasedelen", "Axel Souchet", "Synacktiv", "Andrew Fasano"):
        assert author in flat, author
    # third-party material in the repository is named in the License section
    license_section = flat.split("## License", 1)[1]
    assert "Vector35/sample_plugin" in license_section and "tests/fixtures/PROVENANCE.md" in license_section
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")
    for sentence in (
        "at most 65,536 fields of a line are read",
        "more than 16,777,216 (segment, page) pairs is refused",
        "its table of contents may hold at most 1 MiB, a segment at most 256 MiB",
        "The sidebar's memory view looks for the last access of each byte in at most 64 segments back",
        "A next/previous execution or access search that finds nothing",
        "it runs as a cancellable background task",
    ):
        assert sentence in flat, sentence
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target


def test_no_author_byline_in_the_readme():
    readme = _read("README.md")
    assert "Kazuma " + "Matsumoto" not in readme  # the name belongs in LICENSE and plugin.json only
    lowered = readme.lower()
    for phrase in ("co-authored" + "-by", "generated " + "with", "anthro" + "pic", "clau" + "de"):
        assert phrase not in lowered, phrase


@pytest.mark.parametrize("name", ["README.md", "plugin.json"])
def test_no_claims_of_superiority(name):
    """Credit others plainly; claim no 'first', 'only', 'best' or 'better' for this extension."""
    flat = " ".join(_read(name).lower().split())
    claim = re.search(r"\b(the|a) (first|only|best|fastest|most complete) (\w+ )?(plugin|extension|tool|port|"
                      r"implementation|explorer)\b|\bfirst to\b", flat)
    assert claim is None, claim.group(0)
    for phrase in ("better than", "faster than", "superior", "unlike tenet", "unlike other"):
        assert phrase not in flat, phrase
