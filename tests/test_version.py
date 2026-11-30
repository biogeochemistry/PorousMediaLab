"""Check the version and release workflow contracts without importing the package."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def poetry_version():
    # The project uses a single-line quoted version in the [tool.poetry] table.
    # This also runs on Python 3.10, before tomllib was added.
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    poetry = re.search(
        r"^\[tool\.poetry\]\n(.*?)(?=^\[|\Z)", project, re.MULTILINE | re.DOTALL
    )
    assert poetry, "Missing [tool.poetry] table"
    versions = re.findall(r'^version\s*=\s*"([^"]+)"\s*$', poetry[1], re.MULTILINE)
    assert len(versions) == 1, "Expected one version in [tool.poetry]"
    return versions[0]


def test_source_version_matches_poetry():
    source = ast.parse((ROOT / "porousmedialab/__init__.py").read_text(encoding="utf-8"))
    fallbacks = [
        node.value.value
        for node in ast.walk(source)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets)
        and isinstance(node.value, ast.Constant)
    ]
    assert fallbacks == [poetry_version()]


def test_changelog_has_current_version_heading():
    version = re.escape(poetry_version())
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{version}\](?: - .+)?$", changelog, re.MULTILINE)


@pytest.fixture(scope="module")
def publish_workflow():
    path = ROOT / ".github/workflows/publish.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_publish_workflow_uses_release_trigger_and_job_scoped_oidc(publish_workflow):
    # PyYAML follows YAML 1.1 and parses the plain key "on" as True.
    assert publish_workflow.get(True, publish_workflow.get("on")) == {
        "release": {"types": ["published"]},
    }
    assert publish_workflow["permissions"] == {"contents": "read"}

    jobs = publish_workflow["jobs"]
    for name, job in jobs.items():
        if name != "publish":
            permissions = job.get("permissions", {})
            assert permissions == "read-all" or (
                isinstance(permissions, dict)
                and all(access in ("read", "none") for access in permissions.values())
            ), name

    assert jobs["smoke"]["needs"] == "build"
    publish = jobs["publish"]
    assert publish["needs"] == ["build", "smoke"]
    environment = publish["environment"]
    assert (environment["name"] if isinstance(environment, dict) else environment) == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    assert any(
        step.get("uses") == "pypa/gh-action-pypi-publish@release/v1"
        for step in publish["steps"]
    )


@pytest.mark.parametrize(
    ("version", "fallback", "env_overrides", "error"),
    [
        pytest.param("4.0.0", "4.0.0", {}, None, id="final"),
        pytest.param(
            "4.0.0", "4.0.0", {"RELEASE_TAG": "v4.0.1"}, "must match", id="wrong-tag",
        ),
        pytest.param(
            "4.0.0", "4.0.0", {"GITHUB_REF": "refs/tags/v4.0.1"}, "must match", id="wrong-ref",
        ),
        pytest.param("4.0.0", "4.0.1", {}, "Source fallback", id="wrong-fallback"),
        pytest.param(
            "4.0.0", "4.0.0", {"RELEASE_PRERELEASE": "true"}, "prerelease flag", id="flag-on-final",
        ),
        pytest.param("4.0.0rc1", "4.0.0rc1", {}, "prerelease flag", id="flag-off-prerelease"),
        pytest.param(
            "4.0.0rc1", "4.0.0rc1", {"RELEASE_PRERELEASE": "true"}, None, id="release-candidate",
        ),
        pytest.param(
            "4.0.0.dev1", "4.0.0.dev1", {"RELEASE_PRERELEASE": "true"}, None, id="dev-release",
        ),
        pytest.param(
            "4.0.0rc1.post1", "4.0.0rc1.post1", {"RELEASE_PRERELEASE": "true"},
            None, id="prerelease-post",
        ),
        pytest.param("4.0.0.post1", "4.0.0.post1", {}, None, id="final-post"),
    ],
)
def test_publish_workflow_release_guard(publish_workflow, tmp_path, version, fallback, env_overrides, error):
    if sys.version_info < (3, 11):
        pytest.skip("The workflow guard uses tomllib on Python 3.11 or newer")

    guard = next(step for step in publish_workflow["jobs"]["build"]["steps"] if step.get("id") == "release")
    assert guard["env"] == {
        "RELEASE_TAG": "${{ github.event.release.tag_name }}",
        "RELEASE_PRERELEASE": "${{ github.event.release.prerelease }}",
    }
    script = re.fullmatch(r"python - <<'PY'\n(.*)\nPY\n?", guard["run"], re.DOTALL)
    assert script, "Missing release tag guard"

    (tmp_path / "pyproject.toml").write_text(f'[tool.poetry]\nversion = "{version}"\n', encoding="utf-8")
    package = tmp_path / "porousmedialab"
    package.mkdir()
    (package / "__init__.py").write_text(f'__version__ = "{fallback}"\n', encoding="utf-8")
    output = tmp_path / "github_output"
    output.touch()

    tag = f"v{version}"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_REF": f"refs/tags/{tag}",
        "RELEASE_TAG": tag,
        "RELEASE_PRERELEASE": "false",
        **env_overrides,
    }
    result = subprocess.run(
        [sys.executable, "-c", script[1]], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    if error is None:
        assert result.returncode == 0, result.stderr
        assert output.read_text(encoding="utf-8") == f"version={version}\n"
    else:
        assert result.returncode != 0
        assert error in result.stderr
        assert output.read_text(encoding="utf-8") == ""
