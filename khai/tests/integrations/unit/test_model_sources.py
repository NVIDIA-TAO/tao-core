# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-source providers against stubbed HTTP services (no network): Hugging Face, NGC and mirrors."""

import httpx
import pytest

from khai.core.errors import ProviderError
from khai.integrations.model_sources import HuggingFaceSource, MirrorSource, NgcSource, model_store
from khai.integrations.model_sources.base import Release, ReleaseFile

COMMIT = "a1b2c3"


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Neither of the gateway's key variables is set unless a test sets it."""
    monkeypatch.delenv("NGC_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)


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


def test_a_gated_repo_needs_the_gateways_hf_token(monkeypatch):
    gated = "hf://org/gated@main"
    missing = error(lambda: HuggingFaceSource(client=client(hub)).resolve(gated))
    assert missing.code == "source_key_missing"
    assert missing.message == (
        f"Hugging Face refused {gated} without a token: the repository is gated or private, or does not"
        " exist. Set HF_TOKEN with /hugging_face in the KHAI CLI."
    )
    assert dict(missing.detail) == {"uri": gated, "variable": "HF_TOKEN"}
    monkeypatch.setenv("HF_TOKEN", "hf-wrong")
    refused = error(lambda: HuggingFaceSource(client=client(hub)).resolve(gated))
    assert refused.code == "source_auth" and "hf-wrong" not in str(refused)  # a token was sent and refused
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    assert HuggingFaceSource(client=client(hub)).resolve(gated).pinned == COMMIT


def test_a_public_repo_downloads_without_a_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")  # onboarding writes HF_TOKEN= when it is skipped
    sent = []

    def public(request):
        sent.append(request.headers.get("authorization"))
        return hub(request)

    source = HuggingFaceSource(client=client(public))
    release = source.resolve("hf://google/siglip@main")
    source.fetch(release, release.files[0], tmp_path / "config.json", lambda count: None)
    assert (tmp_path / "config.json").read_bytes() == b"{}" and sent == [None, None]


def gated_files(request):
    """A gated repo as the Hub serves it: its metadata to anyone, its files only with access."""
    if request.url.path.endswith("/revision/main"):
        siblings = [{"rfilename": "config.json", "size": 2}]
        return httpx.Response(200, json={"sha": COMMIT, "siblings": siblings})
    if request.headers.get("authorization") != "Bearer hf-secret":
        return httpx.Response(403)
    return httpx.Response(200, content=b"{}")


def test_a_gated_file_refused_without_a_token_is_a_missing_key(tmp_path, monkeypatch):
    source = HuggingFaceSource(client=client(gated_files))
    release = source.resolve("hf://org/gated@main")
    target = tmp_path / "config.json"
    missing = error(lambda: source.fetch(release, release.files[0], target, lambda count: None))
    assert missing.code == "source_key_missing" and "Set HF_TOKEN with /hugging_face" in missing.message
    assert not target.exists()
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    source.fetch(release, release.files[0], target, lambda count: None)
    assert target.read_bytes() == b"{}"


def test_an_unknown_repo_and_a_failing_hub_are_reported():
    hub_source = HuggingFaceSource(client=client(hub))
    assert error(lambda: hub_source.resolve("hf://org/repo@missing")).code == "source_not_found"
    down = HuggingFaceSource(client=client(lambda request: httpx.Response(503)))
    assert error(lambda: down.resolve("hf://org/repo@main")).code == "source_unavailable"


def test_a_download_refused_at_its_redirect_target_names_that_host(tmp_path):
    """The Hub redirects a file to its CDN; a sandbox that does not allow the CDN refuses the
    connection. The error names the CDN host (never the signed query) and what to check."""

    def hub_then_blocked_cdn(request):
        if request.url.host == "cdn.example.hf.co":
            raise httpx.ConnectError("refused by the sandbox", request=request)
        if request.url.path.endswith(f"/resolve/{COMMIT}/config.json"):
            return httpx.Response(302, headers={"location": "https://cdn.example.hf.co/blob?Signature=s3cret"})
        return hub(request)

    source = HuggingFaceSource(client=client(hub_then_blocked_cdn))
    release = source.resolve("hf://google/siglip@main")
    failed = error(lambda: source.fetch(release, release.files[0], tmp_path / "config.json", lambda _: None))
    assert failed.code == "source_unavailable"
    assert failed.detail["host"] == "cdn.example.hf.co"
    assert "cdn.example.hf.co" in failed.detail["remediation"]
    assert "s3cret" not in str(failed.info.to_dict())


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

    source = NgcSource(client=client(no_exchange))
    release = source.resolve("ngc://nvidia/tao/siglip2_pas:v2.0")
    assert (release.pinned, release.files) == ("v2.0", (ReleaseFile("model.pth", 4),))
    source.fetch(release, release.files[0], tmp_path / "model.pth", lambda count: None)
    assert (tmp_path / "model.pth").read_bytes() == b"pth!"


def test_an_ngc_version_is_listed_and_downloaded_with_a_token_for_the_org(tmp_path, monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "legacy-secret")
    source = NgcSource(client=client(ngc_stub("ngc-token")))
    release = source.resolve("ngc://nvidia/tao/siglip2_pas:v2.0")
    assert (release.pinned, release.files) == ("v2.0", (ReleaseFile("model.pth", 4),))
    source.fetch(release, release.files[0], tmp_path / "model.pth", lambda count: None)
    assert (tmp_path / "model.pth").read_bytes() == b"pth!"


def public_catalog(request):
    """A stub of NGC's public catalog: one public model (PeopleNet), answered only without a header; the
    org routes and every other model refuse a request without a key (401, or 404 for a model that is not
    public)."""
    assert "authorization" not in request.headers, "no header without a key"
    assert request.url.host != "authn.nvidia.com", "no token exchange without a key"
    if request.url.path.startswith("/v2/org/"):
        return httpx.Response(401)
    base = "/v2/models/nvidia/tao/peoplenet/versions/pruned_v2.3.4/files"
    if request.url.path == base:
        return httpx.Response(200, json={"modelFiles": [{"path": "model.onnx", "sizeInBytes": 4}]})
    if request.url.path == f"{base}/model.onnx":
        return httpx.Response(200, content=b"onnx")
    if "forbidden" in request.url.path:
        return httpx.Response(403)
    return httpx.Response(404)


def test_ngc_without_a_key_downloads_a_public_model_from_the_public_catalog(tmp_path, monkeypatch):
    for value in (None, ""):  # unset, or set to nothing (onboarding writes NGC_API_KEY= when skipped)
        if value is not None:
            monkeypatch.setenv("NGC_API_KEY", value)
        source = NgcSource(client=client(public_catalog))
        release = source.resolve("ngc://nvidia/tao/peoplenet:pruned_v2.3.4")
        assert (release.pinned, release.files) == ("pruned_v2.3.4", (ReleaseFile("model.onnx", 4),))
        source.fetch(release, release.files[0], tmp_path / "model.onnx", lambda count: None)
        assert (tmp_path / "model.onnx").read_bytes() == b"onnx"


def test_ngc_without_a_key_names_the_variable_when_the_public_catalog_refuses_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("NGC_API_KEY", "")
    for uri in ("ngc://nvidia/tao/siglip2_pas:v2.0", "ngc://nvidia/forbidden:v1"):  # 404 and 403
        missing = error(lambda: NgcSource(client=client(public_catalog)).resolve(uri))
        assert missing.code == "source_key_missing"
        assert missing.message == (
            f"NGC has no public {uri}: downloading it needs an NGC API key. Set NGC_API_KEY with /ngc_api in"
            " the KHAI CLI."
        )
        assert dict(missing.detail) == {"uri": uri, "variable": "NGC_API_KEY"}
    gone = Release("ngc://nvidia/tao/siglip2_pas:v2.0", "v2.0", (ReleaseFile("model.pth", 4),))
    fetching = error(lambda: NgcSource(client=client(public_catalog)).fetch(
        gone, gone.files[0], tmp_path / "model.pth", lambda count: None
    ))
    assert fetching.code == "source_key_missing"


def test_ngc_without_a_key_keeps_a_server_failure_as_it_is(monkeypatch):
    def failing(request):
        return httpx.Response(503)

    failed = error(lambda: NgcSource(client=client(failing)).resolve("ngc://nvidia/tao/peoplenet:v1"))
    assert failed.code == "source_unavailable"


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


def test_the_models_store_has_a_provider_per_scheme_reading_the_gateways_keys(tmp_path):
    store = model_store(tmp_path, {"mirror": {}})  # the site's sources name no key variable
    assert sorted(store._sources) == ["hf", "ngc"]
    assert all(isinstance(provider, MirrorSource) for provider in store._sources.values())
    uri = "ngc://nvidia/tao/siglip2_pas:v2.0"
    missing = error(lambda: store._sources["ngc"].resolve(uri))  # fails before any request
    assert (missing.code, dict(missing.detail)) == (
        "source_key_missing",
        {"uri": uri, "variable": "NGC_API_KEY"},
    )
