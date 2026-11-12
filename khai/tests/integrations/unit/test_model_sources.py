# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-source providers against stubbed HTTP services (no network): Hugging Face, NGC and mirrors."""

import httpx
import pytest

from khai.core.errors import ProviderError
from khai.integrations.model_sources import HuggingFaceSource, MirrorSource, NgcSource, model_store
from khai.integrations.model_sources.base import ReleaseFile

COMMIT = "a1b2c3"


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def error(call):
    with pytest.raises(ProviderError) as raised:
        call()
    return raised.value


def hub(request):
    """A stub of the Hub: one public repo, one gated (needs the token)."""
    path, auth = request.url.path, request.headers.get("authorization")
    if "gated" in path and auth != "Bearer hf-secret":
        return httpx.Response(401)
    if path.endswith("/revision/main"):
        assert request.url.params["blobs"] == "true"
        return httpx.Response(
            200, json={"sha": COMMIT, "siblings": [{"rfilename": "config.json", "size": 2}]}
        )
    if path.endswith(f"/resolve/{COMMIT}/config.json"):
        return httpx.Response(200, content=b"{}")
    return httpx.Response(404)


def test_a_hub_revision_is_pinned_to_its_commit_and_its_files_downloaded(tmp_path):
    source = HuggingFaceSource(client=client(hub))
    release = source.resolve("hf://google/siglip@main")
    assert (release.pinned, release.files) == (COMMIT, (ReleaseFile("config.json", 2),))
    chunks = []
    source.fetch(release, release.files[0], tmp_path / "config.json", chunks.append)
    assert (tmp_path / "config.json").read_bytes() == b"{}" and sum(chunks) == 2


def test_a_gated_repo_needs_the_token_from_its_environment_variable(monkeypatch):
    refused = error(lambda: HuggingFaceSource("HF_TOKEN", client=client(hub)).resolve("hf://org/gated@main"))
    assert refused.code == "source_auth" and "hf-secret" not in str(refused)
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    assert HuggingFaceSource("HF_TOKEN", client=client(hub)).resolve("hf://org/gated@main").pinned == COMMIT


def test_an_unknown_repo_and_a_failing_hub_are_reported():
    hub_source = HuggingFaceSource(client=client(hub))
    assert error(lambda: hub_source.resolve("hf://org/repo@missing")).code == "source_not_found"
    down = HuggingFaceSource(client=client(lambda request: httpx.Response(503)))
    assert error(lambda: down.resolve("hf://org/repo@main")).code == "source_unavailable"


def ngc_stub(bearer):
    """A stub of NGC: the auth service (a legacy key's token), then a team model's file listing and
    download, which take ``bearer``."""
    return lambda request: ngc(request, bearer)


def ngc(request, bearer="ngc-token"):
    if request.url.host == "authn.nvidia.com":
        assert request.url.params["scope"] == "group/ngc:nvidia"
        assert request.headers["authorization"].startswith("Basic ")  # $oauthtoken and the legacy key
        return httpx.Response(200, json={"token": "ngc-token"})
    assert request.headers.get("authorization") == f"Bearer {bearer}"
    base = "/v2/org/nvidia/team/tao/models/siglip2_pas/versions/v2.0/files"
    if request.url.path == base:
        return httpx.Response(200, json={"modelFiles": [{"path": "model.pth", "sizeInBytes": 4}]})
    if request.url.path == f"{base}/model.pth":
        return httpx.Response(200, content=b"pth!")
    return httpx.Response(404)


def test_a_personal_key_is_the_bearer_token_itself(tmp_path, monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "nvapi-secret")

    def no_exchange(request):
        assert request.url.host != "authn.nvidia.com", "a personal key needs no token exchange"
        return ngc(request, "nvapi-secret")

    source = NgcSource("NGC_API_KEY", client=client(no_exchange))
    release = source.resolve("ngc://nvidia/tao/siglip2_pas:v2.0")
    assert (release.pinned, release.files) == ("v2.0", (ReleaseFile("model.pth", 4),))
    source.fetch(release, release.files[0], tmp_path / "model.pth", lambda count: None)
    assert (tmp_path / "model.pth").read_bytes() == b"pth!"


def test_an_ngc_version_is_listed_and_downloaded_with_a_token_for_the_org(tmp_path, monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "legacy-secret")
    source = NgcSource("NGC_API_KEY", client=client(ngc_stub("ngc-token")))
    release = source.resolve("ngc://nvidia/tao/siglip2_pas:v2.0")
    assert (release.pinned, release.files) == ("v2.0", (ReleaseFile("model.pth", 4),))
    source.fetch(release, release.files[0], tmp_path / "model.pth", lambda count: None)
    assert (tmp_path / "model.pth").read_bytes() == b"pth!"


def test_ngc_without_its_key_is_an_auth_error_that_names_no_secret(monkeypatch):
    monkeypatch.delenv("NGC_API_KEY", raising=False)
    source = NgcSource("NGC_API_KEY", client=client(ngc))
    assert error(lambda: source.resolve("ngc://nvidia/tao/siglip2_pas:v2.0")).code == "source_auth"


def test_a_mirror_serves_its_uris_from_local_paths_and_passes_the_rest_on(tmp_path):
    folder = tmp_path / "siglip"
    (folder / "sub").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "sub" / "w.bin").write_bytes(b"123")
    single = tmp_path / "teacher.pth"
    single.write_bytes(b"pth")
    mirror = MirrorSource(
        {"hf://google/siglip@main": folder, "ngc://mock/tao/pas:v0": single},
        HuggingFaceSource(client=client(hub)),
    )
    release = mirror.resolve("hf://google/siglip@main")
    assert (release.pinned, [f.path for f in release.files]) == ("main", ["config.json", "sub/w.bin"])
    mirror.fetch(release, release.files[1], tmp_path / "copy.bin", lambda count: None)
    assert (tmp_path / "copy.bin").read_bytes() == b"123"
    teacher = mirror.resolve("ngc://mock/tao/pas:v0")
    assert (teacher.pinned, teacher.files) == ("v0", (ReleaseFile("teacher.pth", 3),))
    assert mirror.resolve("hf://google/other@main").pinned == COMMIT
    gone = MirrorSource({"ngc://mock/tao/pas:v0": tmp_path / "gone"}, mirror)
    assert error(lambda: gone.resolve("ngc://mock/tao/pas:v0")).code == "source_not_found"


def test_the_models_store_has_a_provider_per_scheme(tmp_path):
    store = model_store(tmp_path, {"ngc": {"api_key_env": "NGC_API_KEY"}, "mirror": {}})
    assert sorted(store._sources) == ["hf", "ngc"]
    assert all(isinstance(provider, MirrorSource) for provider in store._sources.values())
