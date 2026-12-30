# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The site's stores (``cv/stores.py``) and the container path rewrite of a Job request."""

import json
import os
from pathlib import Path, PurePosixPath
from unittest import mock

import pytest
from harness_support import dataset_folder

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.feasibility import (
    dataset_folder_issues,
    dataset_issues,
    dataset_location_issues,
)
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.site import load_site
from khai.harness.cv.site_files import same_filesystem
from khai.harness.cv.stores import ContainerPaths, Stores

ROOTS = load_cv_defaults()["packs"]["container"]["roots"]


def local(root):
    return {"backend": "local", "root": str(root)}


def codes_and_paths(issues):
    return [(issue["code"], issue["path"]) for issue in issues]


def test_relative_roots_resolve_against_the_site_folder(tmp_path):
    stores = Stores.load({"data": local("datasets"), "models": local("models")}, tmp_path)
    assert (stores.data, stores.models) == (tmp_path / "datasets", tmp_path / "models")


def test_a_store_backend_this_release_does_not_run_is_refused(tmp_path):
    with pytest.raises(ValidationError) as raised:
        Stores.load({"data": {"backend": "s3", "bucket": "b"}, "models": local("m")}, tmp_path)
    assert raised.value.code == "unsupported_store"


def test_the_site_file_declares_its_stores(tmp_path):
    site = tmp_path / "site.json"
    site.write_text(
        json.dumps({"bindings": [], "stores": {"data": local("d"), "models": local("m"), "sources": {}}})
    )
    assert load_site(site).stores == Stores(tmp_path / "d", tmp_path / "m", {})
    site.write_text(json.dumps({"stores": {"data": local("d")}}))
    assert load_site(site).stores == Stores(tmp_path / "d", tmp_path / "models", {})


def test_a_site_that_names_no_stores_has_them_beside_its_site_file(tmp_path):
    site, stores = tmp_path / "site.json", Stores(tmp_path / "data", tmp_path / "models", {})
    assert load_site(site).stores == stores  # there is no file
    site.write_text("{}")
    assert load_site(site).stores == stores


def test_the_retired_key_settings_load_only_when_they_name_the_gateways_variables(tmp_path):
    site, stores = tmp_path / "site.json", {"data": local("d"), "models": local("m")}
    mirror = {"hf://org/repo@main": "/srv/repo"}
    onboarded = {"ngc": {"api_key_env": "NGC_API_KEY"}, "hf": {"token_env": "HF_TOKEN"}, "mirror": mirror}
    site.write_text(json.dumps({"stores": {**stores, "sources": onboarded}}))
    assert load_site(site).stores.sources == {"mirror": mirror}  # what an earlier onboarding wrote
    for source, setting, variable in (("ngc", "api_key_env", "NGC_API_KEY"), ("hf", "token_env", "HF_TOKEN")):
        site.write_text(json.dumps({"stores": {**stores, "sources": {source: {setting: "TEAM_KEY"}}}}))
        with pytest.raises(ValidationError) as raised:
            load_site(site)  # the gateway would not read TEAM_KEY: refused rather than ignored
        assert raised.value.code == "invalid_config"
        assert raised.value.message == (
            f"stores.sources.{source}.{setting} names TEAM_KEY, which is no longer read: the gateway reads"
            f" {variable} from its .env. Put the key in {variable} and remove stores.sources.{source} from"
            " the site file."
        )


def test_a_dataset_must_sit_under_the_data_store(tmp_path):
    context = CvContext(bindings={}, stores=Stores(tmp_path / "d", tmp_path / "m"))
    data = {
        "proxy": str(tmp_path / "d" / "pas" / "proxy"),
        "benchmark": {"uri": f"file://{tmp_path}/elsewhere", "sealed": True},
        "mining_pool": {"local": str(tmp_path / "d" / "../outside")},
    }
    assert codes_and_paths(dataset_location_issues(context, data)) == [
        ("dataset_outside_stores", ["data", "benchmark", "uri"]),
        ("dataset_outside_stores", ["data", "mining_pool", "local"]),
    ]
    assert dataset_location_issues(CvContext(bindings={}), data) == []


def test_datasets_under_one_folder_outside_the_store_are_brought_in_together(tmp_path):
    """The roles of one dataset folder (as a user names them) get one command for the folder, under a
    name the store has not taken yet, and each role its path there."""
    store, dataset = tmp_path / "store", tmp_path / "home" / "pas-v3.1-light"
    for role in ("bm", "px", "mine"):
        (dataset / role).mkdir(parents=True)
    (store / "pas-v3.1-light").mkdir(parents=True)  # an earlier copy keeps its name
    context = CvContext(bindings={}, stores=Stores(store, tmp_path / "m"))
    roles = {"benchmark": "bm", "proxy": "px", "mining_pool": "mine"}
    data = {role: str(dataset / folder) for role, folder in roles.items()}

    issues = dataset_location_issues(context, data)

    target = store / "pas-v3.1-light-2"
    assert [issue["code"] for issue in issues] == ["dataset_outside_stores"] * 3
    for issue in issues:
        assert issue["commands"] == [f"cp -al {dataset} {target}", f"mv {dataset} {target}"]
    suggested = [issue["suggested_location"] for issue in issues]
    assert suggested == [str(target / name) for name in roles.values()]
    message = issues[0]["message"]
    assert f"is outside the site's data store {store}: the gear containers see only the data store" in message
    assert f"`cp -al {dataset} {target}` (hard links on the same filesystem: no extra space" in message
    assert f"then use {target / 'bm'}" in message


def test_a_dataset_on_another_filesystem_is_copied_whole_and_paths_are_quoted(tmp_path):
    store, dataset = tmp_path / "store", tmp_path / "my data"
    dataset.mkdir()
    store.mkdir()
    context = CvContext(bindings={}, stores=Stores(store, tmp_path / "m"))
    with mock.patch("khai.harness.cv.site_files.same_filesystem", return_value=False):
        (issue,) = dataset_location_issues(context, {"proxy": str(dataset)})
    target = store / "my data"
    assert issue["commands"] == [f"cp -a '{dataset}' '{target}'", f"mv '{dataset}' '{target}'"]
    assert "(a copy: another filesystem)" in issue["message"]


def test_no_command_copies_a_folder_that_holds_the_store_or_a_relative_path(tmp_path):
    """Datasets whose only common folder holds the store are brought in one by one; a folder that holds
    the store itself, or a relative path, gets no command."""
    store = tmp_path / "work" / "store"
    store.mkdir(parents=True)
    (tmp_path / "work" / "a").mkdir()
    (tmp_path / "work" / "b").mkdir()
    context = CvContext(bindings={}, stores=Stores(store, tmp_path / "m"))
    data = {"proxy": str(tmp_path / "work" / "a"), "benchmark": str(tmp_path / "work" / "b")}
    issues = dataset_location_issues(context, data)
    assert [issue["suggested_location"] for issue in issues] == [str(store / "a"), str(store / "b")]

    issues = dataset_location_issues(context, {"proxy": str(tmp_path / "work"), "benchmark": "relative/x"})
    assert [issue["code"] for issue in issues] == ["dataset_outside_stores"] * 2
    assert not any("commands" in issue for issue in issues)


def test_no_command_brings_into_the_store_a_dataset_folder_that_is_not_there(tmp_path):
    """A folder that is not there is reported as such, whether or not the site has stores: no copy or move
    command is suggested for it, and the folders that are there still get theirs."""
    store, home = tmp_path / "store", tmp_path / "home"
    store.mkdir()
    data = {"proxy": dataset_folder(home / "pas", "proxy"), "mining_pool": str(home / "pas" / "missingpool")}
    workflow = resolve_workflow("deft_mining")

    issues = dataset_issues(CvContext(bindings={}, stores=Stores(store, tmp_path / "m")), data, workflow)

    assert codes_and_paths(issues) == [
        ("dataset_not_found", ["data", "mining_pool"]),
        ("dataset_outside_stores", ["data", "proxy"]),
    ]
    assert issues[0]["message"] == (
        f"The mining_pool dataset folder {home / 'pas' / 'missingpool'} does not exist on the gateway's"
        " machine. Give the folder that holds the mining_pool annotations.jsonl and images/"
    )
    assert "commands" not in issues[0]
    assert issues[1]["commands"][0].startswith(f"cp -al {home / 'pas' / 'proxy'} ")
    without_stores = dataset_issues(CvContext(bindings={}), data, workflow)
    assert codes_and_paths(without_stores) == [("dataset_not_found", ["data", "mining_pool"])]


def test_the_dataset_folder_check_reads_only_the_folders_a_plan_stages(tmp_path):
    """Checked: each role the workflow stages, a ``file://`` URI and a mining pool's sources. Left out: an
    ``if_present`` role, a role the workflow does not read, and a location the gateway cannot look at."""
    missing = tmp_path / "missing"
    data = {
        "proxy": f"file://{missing}",
        "mining_pool": {"real": {"uri": str(missing)}},
        "benchmark": {"uri": str(missing), "if_present": True},
        "calibration": str(missing),
    }
    workflow = resolve_workflow("deft_mining")

    assert codes_and_paths(dataset_folder_issues(data, workflow)) == [
        ("dataset_not_found", ["data", "proxy"]),
        ("dataset_not_found", ["data", "mining_pool", "real", "uri"]),
    ]
    assert dataset_folder_issues({"proxy": "s3://data/proxy", "mining_pool": "relative/pool"}, workflow) == []
    file = tmp_path / "file"
    file.write_text("")
    (issue,) = dataset_folder_issues({"proxy": str(file)})
    assert issue["message"].startswith(f"The proxy dataset folder {file} is not a folder.")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_a_dataset_folder_the_gateway_cannot_read_is_reported_and_its_contents_left_to_staging(tmp_path):
    proxy, pool = tmp_path / "proxy", tmp_path / "pool"
    proxy.mkdir()
    pool.mkdir()  # empty: what it holds is staging's check
    proxy.chmod(0)
    try:
        issues = dataset_folder_issues({"proxy": str(proxy), "mining_pool": str(pool)})
    finally:
        proxy.chmod(0o755)
    assert codes_and_paths(issues) == [("dataset_not_found", ["data", "proxy"])]
    assert f"{proxy} is not readable by the gateway (check its permissions)" in issues[0]["message"]


def test_the_same_filesystem_check_follows_the_nearest_existing_folder(tmp_path):
    assert same_filesystem(tmp_path / "missing" / "data", tmp_path)
    with mock.patch.object(Path, "stat", side_effect=OSError):  # nothing can be read
        assert not same_filesystem(tmp_path, tmp_path)


def test_store_paths_are_rewritten_to_the_container_roots_and_references_kept(tmp_path):
    paths = ContainerPaths.of(Stores(tmp_path / "d", tmp_path / "m"), ROOTS)
    ref = {"schema": "model-checkpoint", "sha256": "a" * 64, "uri": f"file://{tmp_path}/objects/a"}
    job = {
        "payload": {
            "options": {"location": f"{tmp_path}/d/pas/proxy", "role": "proxy"},
            "config": {"model": {"snapshot": f"{tmp_path}/m/hf/google/siglip/abc"}},
            "inputs": [ref],
            "output": ".",
            "already": "/khai/data/pas",
        }
    }
    payload = paths.translate(job)["payload"]
    assert payload["options"] == {"location": "/khai/data/pas/proxy", "role": "proxy"}
    assert payload["config"]["model"]["snapshot"] == "/khai/models/hf/google/siglip/abc"
    assert payload["inputs"] == [ref]
    assert (payload["output"], payload["already"]) == (".", "/khai/data/pas")
    assert [(m.target, m.read_only) for m in paths.mounts] == [
        ("/khai/data", True),
        ("/khai/models", True),
    ]


def test_a_host_path_outside_every_store_is_refused(tmp_path):
    with pytest.raises(ValidationError) as raised:
        ContainerPaths.of(Stores(tmp_path / "d", tmp_path / "m"), ROOTS).translate({"location": "/home/x"})
    assert raised.value.code == "path_outside_stores"


def test_a_dataset_with_an_absolute_symlink_is_reported_and_a_relative_one_is_not(tmp_path):
    data = tmp_path / "d"
    (data / "raw" / "val").mkdir(parents=True)
    (data / "pas" / "proxy").mkdir(parents=True)
    (data / "pas" / "proxy" / "images").symlink_to(data / "raw" / "val")
    (data / "pas" / "pool").mkdir()
    (data / "pas" / "pool" / "images").symlink_to("../../raw/val")
    context = CvContext(bindings={}, stores=Stores(data, tmp_path / "m"))
    data_paths = {"proxy": str(data / "pas" / "proxy"), "mining_pool": str(data / "pas" / "pool")}
    assert codes_and_paths(dataset_location_issues(context, data_paths)) == [
        ("dataset_absolute_link", ["data", "proxy"])
    ]


def test_research_pack_folders_are_mounted_read_only_and_host_paths_are_matched_first(tmp_path):
    stores = Stores(PurePosixPath("/khai/data/datasets"), tmp_path / "m")
    paths = ContainerPaths.of(stores, ROOTS, ("/opt/packs/mypack", "siglip2-pas"))
    (pack,) = [mount for mount in paths.mounts if mount.source == "/opt/packs/mypack"]
    assert pack.read_only and PurePosixPath(pack.target).parent == PurePosixPath("/khai/packs")
    assert paths.translate({"pack": "/opt/packs/mypack"}) == {"pack": str(pack.target)}
    assert paths.translate({"x": "/khai/data/datasets/pas"}) == {"x": "/khai/data/pas"}
