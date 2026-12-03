"""The library package's guarantees (docs/library.md): archives, manifests, skills, marketplaces."""

import io
import json
import stat
import zipfile

import pytest

from harness.library import (
    ArchiveLimits,
    ArchiveRefused,
    LocalSource,
    PluginCache,
    RepoSource,
    canonical_archive,
    content_hash,
    inspect,
    inspect_files,
    load_plugin,
    local_source,
    marketplace,
    read_archive,
    read_repo_file,
    read_repo_folder,
)

LIMITS = ArchiveLimits(max_files=50, max_unpacked_bytes=1_000_000)
MANIFEST = json.dumps({"name": "demo", "version": "1.0.0", "description": "A demo."}).encode()
SKILL = b"---\nname: greet\ndescription: Says hello.\n---\nSay hello.\n"


def _zip(files: dict[str, bytes], *, date=(2020, 1, 1, 0, 0, 0), links: tuple[str, ...] = ()) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for path, content in files.items():
            info = zipfile.ZipInfo(path, date_time=date)
            if path in links:
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, content)
    return out.getvalue()


def _plugin_files(**extra: bytes) -> dict[str, bytes]:
    return {"plugin.json": MANIFEST, "skills/greet/SKILL.md": SKILL, **extra}


def _refused(call) -> str:
    with pytest.raises(ArchiveRefused) as raised:
        call()
    return raised.value.code


# --- reading an archive --------------------------------------------------------------


def test_a_zip_under_one_top_folder_reads_like_one_at_its_root():
    flat = read_archive(_zip(_plugin_files()), LIMITS)
    nested = read_archive(_zip({f"demo/{p}": c for p, c in _plugin_files().items()}), LIMITS)

    assert flat == nested == _plugin_files()


def test_operating_system_junk_is_skipped():
    files = read_archive(
        _zip(_plugin_files(**{
            "__MACOSX/skills/._SKILL.md": b"x", ".DS_Store": b"x", "skills/Thumbs.db": b"x", "skills/._greet": b"x",
        })),
        LIMITS,
    )

    assert set(files) == {"plugin.json", "skills/greet/SKILL.md"}


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"not a zip", "not_a_zip"),
        (_zip({}), "empty"),
        (_zip({"../evil.txt": b"x"}), "unsafe_path"),
        (_zip({"/etc/passwd": b"x"}), "unsafe_path"),
        (_zip({"a\\b.txt": b"x"}), "unsafe_path"),
        (_zip({"plugin.json": MANIFEST, "link": b"/etc/passwd"}, links=("link",)), "unsafe_path"),
    ],
)
def test_an_archive_that_isnt_safe_is_refused(data, code):
    assert _refused(lambda: read_archive(data, LIMITS)) == code


def test_the_limits_are_enforced():
    many = _zip({f"f{i}.txt": b"x" for i in range(4)})
    big = _zip({"a.txt": b"x" * 60, "b.txt": b"x" * 60})

    assert _refused(lambda: read_archive(many, ArchiveLimits(max_files=3, max_unpacked_bytes=1000))) == "too_many_files"
    assert _refused(lambda: read_archive(big, ArchiveLimits(max_files=10, max_unpacked_bytes=100))) == "too_large"


def test_the_hash_and_canonical_archive_depend_only_on_paths_and_bytes():
    files = _plugin_files()
    reordered = dict(reversed(list(files.items())))
    first = read_archive(_zip(files, date=(2020, 1, 1, 0, 0, 0)), LIMITS)
    second = read_archive(_zip(reordered, date=(2024, 6, 1, 12, 0, 0)), LIMITS)

    assert content_hash(first) == content_hash(second)
    assert content_hash(first).startswith("sha256:")
    assert canonical_archive(first) == canonical_archive(second)
    assert content_hash(first) != content_hash({**first, "extra.txt": b""})
    assert read_archive(canonical_archive(first), LIMITS) == first


# --- a repository zip ----------------------------------------------------------------


def _repo() -> bytes:
    return _zip({
        "repo-abc123/README.md": b"readme",
        "repo-abc123/plugins/demo/plugin.json": MANIFEST,
        "repo-abc123/plugins/demo/skills/greet/SKILL.md": SKILL,
        "repo-abc123/plugins/other/plugin.json": b"{}",
    })


def test_one_folder_of_a_repository_is_rebased_to_that_folder():
    assert read_repo_folder(_repo(), "plugins/demo", LIMITS) == _plugin_files()
    assert _refused(lambda: read_repo_folder(_repo(), "plugins/missing", LIMITS)) == "empty"
    assert _refused(lambda: read_repo_folder(_zip({"a/x": b"", "b/y": b""}), "", LIMITS)) == "not_a_repository"


def test_only_the_folders_files_count_against_the_limits():
    limits = ArchiveLimits(max_files=2, max_unpacked_bytes=1_000_000)

    assert len(read_repo_folder(_repo(), "plugins/demo", limits)) == 2


def test_one_file_of_a_repository():
    assert read_repo_file(_repo(), "README.md", max_bytes=100) == b"readme"
    assert read_repo_file(_repo(), "missing.md", max_bytes=100) is None
    assert _refused(lambda: read_repo_file(_repo(), "README.md", max_bytes=3)) == "too_large"


# --- manifests and skills ------------------------------------------------------------


def test_a_plugin_loads_with_its_summary():
    plugin = load_plugin(_plugin_files())

    assert (plugin.name, plugin.version) == ("demo", "1.0.0")
    summary = plugin.summary()
    assert summary["skills"] == [{"name": "greet", "description": "Says hello."}]
    assert summary["description"] == "A demo."
    assert summary["warnings"] == []
    assert plugin.content_hash == content_hash(_plugin_files())


def test_manifests_present_must_agree_on_name_and_version():
    other = json.dumps({"name": "demo", "version": "2.0.0"}).encode()

    files = _plugin_files(**{".claude-plugin/plugin.json": other})

    assert _refused(lambda: load_plugin(files)) == "manifests_disagree"
    # Any one of the three is enough.
    assert load_plugin({".codex-plugin/plugin.json": MANIFEST}).name == "demo"


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({"skills/greet/SKILL.md": SKILL}, "no_manifest"),
        ({"plugin.json": b"{not json"}, "bad_manifest"),
        ({"plugin.json": json.dumps({"name": "Demo Plugin", "version": "1.0.0"}).encode()}, "bad_name"),
        ({"plugin.json": json.dumps({"name": "demo", "version": "1.0"}).encode()}, "bad_version"),
        ({"plugin.json": json.dumps({"name": "demo", "version": "1.0.0", "skills": "../out"}).encode()}, "bad_manifest"),
    ],
)
def test_a_manifest_that_isnt_right_is_refused(files, code):
    assert _refused(lambda: load_plugin(files)) == code


def test_a_skills_name_must_match_its_folder():
    files = _plugin_files(**{"skills/greet/SKILL.md": SKILL.replace(b"name: greet", b"name: wave")})

    assert _refused(lambda: load_plugin(files)) == "bad_skill"


def test_a_skill_without_frontmatter_is_refused():
    assert _refused(lambda: load_plugin(_plugin_files(**{"skills/greet/SKILL.md": b"Say hello."}))) == "bad_skill"


def test_frontmatter_claude_takes_but_strict_yaml_refuses_loads_with_a_warning():
    lenient = b"---\nname: greet\ndescription: Use when: someone says hi\n---\nSay hello.\n"

    plugin = load_plugin(_plugin_files(**{"skills/greet/SKILL.md": lenient}))

    assert plugin.skills[0].description == "Use when: someone says hi"
    assert any("skills/greet/SKILL.md" in warning for warning in plugin.warnings)


def test_a_connector_that_starts_a_command_is_listed_with_its_problem():
    connectors = json.dumps({"mcpServers": {
        "local": {"command": "npx", "args": ["server"]},
        "remote": {"url": "https://mcp.example.test/mcp"},
        "keyed": {"url": "https://mcp.example.test/mcp", "headers": {"Authorization": "Bearer ${API_TOKEN}"}},
    }}).encode()

    plugin = load_plugin(_plugin_files(**{".mcp.json": connectors}))

    by_name = {c.name: c for c in plugin.components.connectors}
    assert by_name["local"].kind == "local" and by_name["local"].problem
    assert by_name["remote"].problem is None
    assert "API_TOKEN" in (by_name["keyed"].problem or "")
    assert plugin.summary()["connectors"] == [
        {"name": "keyed", "kind": "remote"}, {"name": "local", "kind": "local"}, {"name": "remote", "kind": "remote"},
    ]
    assert "Connectors that start a local command can't run here." in plugin.warnings


def test_inspecting_an_upload_gives_the_plugin_and_its_canonical_zip():
    upload = _zip({f"demo/{p}": c for p, c in _plugin_files().items()})

    inspected = inspect.inspect_archive(upload, LIMITS)

    assert inspected.plugin.name == "demo"
    assert inspected.archive == canonical_archive(_plugin_files())
    assert inspect_files(_plugin_files()).archive == inspected.archive


def test_the_cache_keeps_the_most_recently_used_versions():
    cache = PluginCache(limit=2)
    plugins = [
        load_plugin({"plugin.json": json.dumps({"name": "demo", "version": f"1.0.{n}"}).encode()}) for n in range(3)
    ]

    cache.put(plugins[0])
    cache.put(plugins[1])
    assert cache.get(plugins[0].content_hash) is plugins[0]
    cache.put(plugins[2])

    assert cache.get(plugins[1].content_hash) is None
    assert cache.get(plugins[0].content_hash) is plugins[0]
    assert cache.get(plugins[2].content_hash) is plugins[2]


# --- marketplaces --------------------------------------------------------------------


def test_a_marketplace_lists_local_folders_and_hands_the_rest_to_the_service():
    raw = json.dumps({"plugins": [
        {"name": "here", "description": "Local.", "source": "./plugins/here"},
        {"name": "there", "source": {"source": "local", "path": "plugins/there/"}},
        {"name": "remote", "source": {"source": "github", "repo": "owner/repo"}},
        {"name": "unknown", "source": {"source": "npm", "package": "x"}},
        {"description": "no name"},
        "not an entry",
    ]}).encode()
    seen = []

    def repo_source(source):
        seen.append(source)
        if source.get("source") == "github":
            owner, repo = source["repo"].split("/")
            return RepoSource(owner, repo, "", None, None)
        return None

    listings = marketplace.read_marketplace(raw, repo_source)

    assert [(x.name, x.description, x.source) for x in listings] == [
        ("here", "Local.", LocalSource("plugins/here")),
        ("there", None, LocalSource("plugins/there")),
        ("remote", None, RepoSource("owner", "repo", "", None, None)),
        ("unknown", None, None),
    ]
    assert [s["source"] for s in seen] == ["github", "npm"]


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"plugins": {}}'])
def test_a_marketplace_that_lists_nothing_is_refused(raw):
    assert _refused(lambda: marketplace.read_marketplace(raw, lambda source: None)) == "bad_marketplace"


@pytest.mark.parametrize("path", ["/abs/path", "https://example.test/x", "..", "../sibling", "a/../../b"])
def test_a_local_source_never_leaves_the_marketplace_folder(path):
    assert local_source(path) is None


def test_the_marketplace_folder_itself_is_the_empty_path():
    assert local_source("./") == LocalSource("")
