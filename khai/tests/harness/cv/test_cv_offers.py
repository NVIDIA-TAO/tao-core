# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The describe documents' offers (``khai.harness.cv.offers``): ``DescribeStore``'s round trip and
atomic write, ``Offers.image_for``'s candidates and tie-breaks, ``Offers.missing``, ``fetch.fill``
and ``Offers.configured``, and the golden routing of the three shipped images' real describe
documents (``fixtures/describe/``: ``khai-op describe`` run as each Dockerfile sets it — under
``KHAI_STACK=model,data KHAI_DECLARES=model`` for the pytorch image, ``KHAI_STACK=data
KHAI_DECLARES=data`` for data_services, ``KHAI_STACK=deploy KHAI_DECLARES=deploy`` for deploy and
``KHAI_STACK=hpo`` for the hpo gear's image), and the refusal of a name two images declare.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from describe_fixtures import offers as fixture_offers
from describe_fixtures import synthetic_offers

from khai.core.cv.api import API_VERSION as CORE_API
from khai.core.cv.container import Label
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema import CONTRACT_VERSION as CV_CONTRACT
from khai.core.cv.schema import PackManifest
from khai.core.cv.workflows.declarations import Declarations
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import ValidationError
from khai.harness.cv.offers import DescribeStore, ImageRouting, Offers, digest_of, fill
from khai.harness.cv.offers import offers as offers_module
from khai.harness.cv.offers.check import (
    HOST,
    IMAGE_REMEDIATION,
    PLUGIN_REMEDIATION,
    check_image,
    refuse_incompatible,
)
from khai.harness.cv.offers.offers import DUPLICATE_DECLARATION
from khai.harness.cv.registries.models import BindingRequest, ModelRegistry, ModelSpec, catalog_specs
from khai.harness.cv.registries.packaged import task_profiles
from khai.harness.cv.runner.operations import Target, component_payload
from khai.op.api import API_VERSION as OP_API

FIXTURES = Path(__file__).parent / "fixtures" / "describe"
BUILT_IN_CONFIG = Path(__file__).parents[3] / "apps" / "config" / "cv-site.json"


def host_api():
    """The ``{"op": major, "core": major}`` a plug-in built against this host declares."""
    return {"op": OP_API[0], "core": CORE_API[0]}
MODEL = "siglip2-pas"
OWN_MODEL = "tiny-referring"  # a model of no image: the site's own pack, bound by its folder
OWN_PACK = "/site/packs/tiny_referring"
PACK = "/packs/siglip2-pas"
# Upstream's ``khai/apps/config/cv-site.json`` ``data_gear.execution`` (``origin/khai`` 65e9016): the
# image order, the default (``pytorch``) and the 16-row ``operation_images`` table the golden test
# reproduces. Two of its rows name an image that no longer offers the operation (``mine`` and
# ``pseudo_label`` are model-free and run in the data image): an override naming an image that is
# not a candidate is ignored.
IMAGE_ORDER = ("pytorch", "deploy", "data_services")
BASE_TABLE = {
    "analyze": "data_services",
    "check_disjoint": "data_services",
    "check_embeddings": "data_services",
    "compile": "deploy",
    "distill": "pytorch",
    "evaluate": "pytorch",
    "export": "pytorch",
    "measure": "deploy",
    "mine": "pytorch",
    "predict": "pytorch",
    "probe": "data_services",
    "profile": "data_services",
    "pseudo_label": "pytorch",
    "quantize": "pytorch",
    "snapshot": "data_services",
    "train": "pytorch",
}
# operation -> the gear module whose method a Job of it carries (the documents say it: each
# method's contract and the methods a stack lists per operation)
JOB_MODULE = {
    "analyze": "gap_analysis",
    "compile": "compile",
    "distill": "distill",
    "measure": "measure",
    "mine": "mining",
    "pseudo_label": "auto_labeling",
    "quantize": "quantize",
    "select": "mining",
}


def document(operations, models=(), stacks=None):
    """A minimal describe document: ``operations`` listed, ``capabilities.models``, ``stacks`` and
    the contract of every method a stack lists (``capabilities.methods``: its module and its
    operation), which is where the offers read an operation's gear module from."""
    methods = {
        f"{JOB_MODULE[operation]}.{name}": {"operation": operation}
        for stack in (stacks or {}).values()
        for operation, names in stack.items()
        for name in names
    }
    return {
        "operations": {operation: 1 for operation in operations},
        "capabilities": {"models": list(models), "stacks": stacks or {}, "methods": methods},
    }


def described(doc):
    """``doc`` with the contract versions ``khai-op describe`` writes and ``check_image`` reads."""
    return {
        **doc,
        "container_contract": HOST.container_contract,
        "capabilities": {
            **doc["capabilities"],
            "versions": {"cv_contract": HOST.cv_contract},
            "plugins": {"model": {"khai_api": host_api()}},
        },
    }


def job(operation, method=None, model="", pack=""):
    """A Job request as ``OperationClient.request`` writes it: the operation top-level, the PackJob
    payload with the resolved ``options.methods.<module>`` when ``method`` is named. ``pack``: as
    ``ModelRegistry.bind`` gives it — the model id for an image's built-in pack, the pack's folder
    for one the Job brings, "" for a Job with no pack."""
    options = {}
    if method is not None:
        options["methods"] = {JOB_MODULE[operation]: {"name": method, "params": {}}}
    return {
        "operation": operation,
        "payload": {"model": model, "pack": pack, "options": options},
    }


def routing(default="gpu", order=("gpu", "cpu", "deploy"), overrides=None):
    return ImageRouting(default, tuple(order), overrides or {})


class DescribeStoreTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.store = DescribeStore(self.root / "work")

    def test_a_saved_document_loads_back_from_state_describe(self):
        document = {"operations": {"probe": 1}, "capabilities": {"models": []}}
        self.store.save("a" * 64, document)
        self.assertEqual(self.store.load("a" * 64), document)
        self.assertIsNone(self.store.load("b" * 64))
        path = self.root / "work" / "state" / "describe" / f"{'a' * 64}.json"
        self.assertEqual(json.loads(path.read_text()), document)
        self.assertEqual(list(path.parent.glob("*.tmp*")), [])

    def test_a_digest_that_is_not_64_hex_is_refused(self):
        for bad in ("abc", "g" * 64, "a" * 63, ""):
            with self.assertRaises(ValueError, msg=bad):
                self.store.load(bad)
            with self.assertRaises(ValueError, msg=bad):
                self.store.save(bad, {})

    def test_digest_of_is_the_part_after_sha256(self):
        self.assertEqual(digest_of("registry/x@sha256:" + "a" * 64), "a" * 64)


class ImageForTests(unittest.TestCase):
    """``image_for`` over hand-written documents of three fake images: ``gpu`` (model ops and a pack),
    ``cpu`` (dataset services, no models) and ``deploy`` (compile and TensorRT measure)."""

    def setUp(self):
        self.documents = {
            "gpu": document(
                ("train", "predict", "evaluate", "measure", "mine", "probe"),
                models=["toy"],
                stacks={"model": {"measure": ["local_gpu"], "mine": ["knn_embedding"]}},
            ),
            "cpu": document(
                ("probe", "snapshot", "mine"),
                stacks={"data": {"mine": ["knn_embedding", "hybrid_mining"]}},
            ),
            "deploy": document(
                ("compile", "measure"),
                stacks={"deploy": {"measure": ["trt_latency", "trt_accuracy"], "compile": ["tensorrt"]}},
            ),
        }
        self.offers = Offers.from_documents(self.documents, routing())

    def image_for(self, operation, **kwargs):
        return self.offers.image_for(job(operation, **kwargs))

    def test_the_only_image_listing_the_operation_runs_it(self):
        self.assertEqual(self.image_for("train", model="toy", pack="toy"), "gpu")
        self.assertEqual(self.image_for("compile", method="tensorrt"), "deploy")
        self.assertEqual(self.image_for("snapshot"), "cpu")

    def test_a_method_selects_between_the_images_that_list_the_operation(self):
        self.assertEqual(self.image_for("measure", method="trt_latency"), "deploy")
        self.assertEqual(self.image_for("measure", method="trt_accuracy"), "deploy")
        self.assertEqual(self.image_for("measure", method="local_gpu"), "gpu")

    def test_a_job_naming_a_method_no_image_lists_has_no_candidate(self):
        with self.assertRaises(ValidationError) as raised:
            self.image_for("compile", method="openvino")
        self.assertEqual(raised.exception.code, "no_image_for_operation")

    def test_the_documents_say_which_module_serves_an_operation(self):
        """No table of tao-khai maps an operation to a gear module: a method's contract names its
        own operation and a stack lists the methods it serves each operation with."""
        cpu = document(("mine", "select"), stacks={"data": {"mine": ["knn_embedding"], "select": []}})
        cpu["capabilities"]["stacks"]["data"]["select"] = ["knn_embedding"]  # served, not its home
        gpu = document(("score", "mine"), models=["toy"], stacks={"model": {"score": [], "mine": []}})
        offers = Offers.from_documents({"gpu": gpu, "cpu": cpu}, routing(order=("gpu", "cpu")))
        mining = {"methods": {"mining": {"name": "knn_embedding", "params": {}}}}
        select = {"operation": "select", "payload": {"model": "", "pack": "", "options": mining}}
        self.assertEqual(offers._job_method(select["payload"], "select"), ("mining", "knn_embedding"))
        self.assertEqual(offers.image_for(select), "cpu")
        # a score Job carries the mining choice of the selection that follows: no module serves
        # ``score``, so it is routed by its operation and model alone
        score = {"operation": "score", "payload": {"model": "toy", "pack": "toy", "options": mining}}
        self.assertEqual(offers._job_method(score["payload"], "score"), (None, None))
        self.assertEqual(offers.image_for(score), "gpu")
        # a method of the operation's module that no image lists is still the Job's method
        other = {"methods": {"mining": {"name": "other", "params": {}}}}
        self.assertEqual(offers._job_method({"options": other}, "mine"), ("mining", "other"))

    def test_a_document_without_method_contracts_matches_a_listed_method_by_name(self):
        stacks = {"deploy": {"measure": ["trt_latency"]}}
        bare = {"operations": {"measure": 1}, "capabilities": {"stacks": stacks}}
        offers = Offers.from_documents({"deploy": bare}, routing(default="deploy", order=("deploy",)))
        chosen = {"options": {"methods": {"measure": {"name": "trt_latency", "params": {}}}}}
        self.assertEqual(offers._job_method(chosen, "measure"), ("measure", "trt_latency"))
        unlisted = {"options": {"methods": {"measure": {"name": "other", "params": {}}}}}
        self.assertEqual(offers._job_method(unlisted, "measure"), (None, None))

    def test_a_packless_job_prefers_the_image_without_models(self):
        # gpu and cpu both offer probe; the CPU image has no packs
        self.assertEqual(self.image_for("probe"), "cpu")
        self.assertEqual(self.image_for("mine", method="knn_embedding"), "cpu")

    def test_a_job_on_a_built_in_pack_needs_its_model_in_capabilities_models(self):
        # cpu offers probe but lists no models: a probe on the built-in toy pack can only run on gpu
        self.assertEqual(self.image_for("probe", model="toy", pack="toy"), "gpu")
        with self.assertRaises(ValidationError) as raised:
            self.image_for("probe", model="other", pack="other")
        error = raised.exception
        self.assertEqual(error.code, "no_image_for_operation")
        self.assertIn("built-in pack of model 'other'", error.message)
        self.assertEqual(error.detail["model"], "other")

    def test_a_job_that_brings_its_own_pack_matches_on_operation_and_method(self):
        # no image lists the model: the pack travels with the Job, any image that runs the operation
        # (with the method, when named) loads it
        own = {"model": OWN_MODEL, "pack": OWN_PACK}
        self.assertEqual(self.image_for("evaluate", **own), "gpu")
        self.assertEqual(self.image_for("measure", method="local_gpu", **own), "gpu")
        self.assertEqual(self.image_for("measure", method="trt_latency", **own), "deploy")
        with self.assertRaises(ValidationError) as raised:
            self.image_for("measure", method="openvino", **own)
        error = raised.exception
        self.assertEqual(error.code, "no_image_for_operation")
        self.assertNotIn(OWN_MODEL, error.message)  # the model is not why: no image is asked for it
        self.assertIsNone(error.detail["model"])

    def test_a_job_with_its_own_pack_is_not_packless_so_the_default_image_wins_over_the_cpu_one(self):
        # gpu and cpu both offer probe: a pack runs model code, which the CPU rule is not for
        self.assertEqual(self.image_for("probe", model=OWN_MODEL, pack=OWN_PACK), "gpu")
        cpu_first = Offers.from_documents(self.documents, routing(default="deploy", order=("cpu", "gpu")))
        self.assertEqual(cpu_first.image_for(job("probe", model=OWN_MODEL, pack=OWN_PACK)), "cpu")

    def test_an_override_wins_only_among_the_candidates(self):
        offers = Offers.from_documents(
            self.documents, routing(overrides={"probe": "gpu", "snapshot": "deploy"})
        )
        self.assertEqual(offers.image_for(job("probe")), "gpu")
        # deploy does not offer snapshot: the override is no candidate, the CPU rule stands
        self.assertEqual(offers.image_for(job("snapshot")), "cpu")

    def test_default_image_then_config_order_settle_the_rest(self):
        documents = {
            "a": document(("solo",), models=["m"]),
            "b": document(("solo",), models=["m"]),
        }
        for default, expected in (("a", "a"), ("b", "b"), ("c", "a")):
            with self.subTest(default=default):
                offers = Offers.from_documents(documents, routing(default, ("a", "b")))
                self.assertEqual(offers.image_for(job("solo")), expected)

    def test_no_candidate_is_no_image_for_operation(self):
        with self.assertRaises(ValidationError) as raised:
            self.image_for("generate")
        error = raised.exception
        self.assertEqual(error.code, "no_image_for_operation")
        self.assertIn("generate", error.message)
        self.assertEqual(error.detail["operation"], "generate")
        self.assertEqual(sorted(error.detail["offers"]), ["cpu", "deploy", "gpu"])
        self.assertIn("train", error.detail["offers"]["gpu"]["operations"])

    def test_a_configured_image_without_a_document_fails_undescribed_image(self):
        offers = Offers.from_documents(self.documents, routing(order=("gpu", "cpu", "deploy", "ghost")))
        self.assertEqual(offers.undescribed, ("ghost",))
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(job("train", model="toy", pack="toy"))
        self.assertEqual(raised.exception.code, "undescribed_image")
        self.assertIn("ghost", raised.exception.message)


class BoundJobTests(unittest.TestCase):
    """``image_for`` over the Jobs the runner builds (``component_payload``) from real bindings
    (``ModelRegistry.bind``): the catalog's built-in siglip2-pas, and a pack folder of the site's
    whose model no image has."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.pack = Path(holder.name).resolve() / "packs" / "tiny_referring"
        self.pack.mkdir(parents=True)
        built_in = fixture_offers().models()[MODEL]
        manifest = {**built_in, "id": OWN_MODEL, "title": "Tiny"}
        (self.pack / "manifest.json").write_text(json.dumps(manifest))
        # a fresh registry: ``register_external_packs`` mutates it, and the shared fixture one must not
        # keep the test's own model
        self.models = ModelRegistry(catalog_specs(offers=fixture_offers()), defaults=load_defaults())
        self.models.register(
            ModelSpec.from_manifest(
                PackManifest.check(json.loads((self.pack / "manifest.json").read_text()), "manifest"),
                self.models.tasks,
            )
        )
        documents = {
            "gpu": document(("evaluate", "train"), models=[MODEL]),
            "cpu": document(("evaluate", "snapshot")),
        }
        self.offers = Offers.from_documents(documents, routing(order=("cpu", "gpu")))

    def evaluate(self, binding):
        """The ``evaluate`` Job request of ``binding`` as the operation client submits it."""
        payload = component_payload(Target("evaluate", binding), {}, "evaluate.model")
        return {"operation": "evaluate", "payload": payload}

    def test_a_built_in_binding_names_its_model_as_its_pack_and_needs_an_image_that_has_it(self):
        binding = self.models.bind(BindingRequest(MODEL))
        self.assertEqual(binding.pack, MODEL)
        self.assertEqual(self.offers.image_for(self.evaluate(binding)), "gpu")
        without = Offers.from_documents({"cpu": self.offers.documents["cpu"]}, routing(order=("cpu",)))
        with self.assertRaises(ValidationError) as raised:
            without.image_for(self.evaluate(binding))
        self.assertEqual(raised.exception.code, "no_image_for_operation")

    def test_a_binding_of_the_sites_own_pack_names_its_folder_and_runs_where_the_operation_does(self):
        binding = self.models.bind(BindingRequest(OWN_MODEL, self.pack))
        self.assertEqual(binding.pack, str(self.pack))
        self.assertEqual(self.offers.image_for(self.evaluate(binding)), "gpu")  # the default image
        without = Offers.from_documents({"cpu": self.offers.documents["cpu"]}, routing(order=("cpu",)))
        self.assertEqual(without.image_for(self.evaluate(binding)), "cpu")


class SkeletonMethodTests(unittest.TestCase):
    """``image_for`` skips an image whose method for the Job is a registered skeleton
    (``capabilities.methods.<module>.<method>.built`` false), and says so when nothing else offers
    the Job."""

    def setUp(self):
        self.gpu = document(
            ("measure",), models=["toy"], stacks={"model": {"measure": ["local_gpu", "trt_latency"]}}
        )
        self.deploy = document(
            ("compile", "measure"),
            stacks={"deploy": {"measure": ["trt_latency", "trt_accuracy"], "compile": ["tensorrt"]}},
        )
        self.deploy["capabilities"]["methods"] = {
            "compile.tensorrt": {"operation": "compile", "schema": {}, "defaults": {}, "built": True},
            "measure.trt_latency": {"operation": "measure", "schema": {}, "defaults": {}, "built": False},
            "measure.trt_accuracy": {"operation": "measure", "schema": {}, "defaults": {}},
        }

    def offers(self, **documents):
        return Offers.from_documents(documents, routing(order=tuple(documents)))

    def test_a_built_method_routes_to_its_image(self):
        offers = self.offers(deploy=self.deploy)
        self.assertEqual(offers.image_for(job("compile", method="tensorrt")), "deploy")

    def test_an_entry_without_the_mark_is_built(self):
        offers = self.offers(deploy=self.deploy)
        self.assertEqual(offers.image_for(job("measure", method="trt_accuracy")), "deploy")

    def test_an_image_whose_method_is_a_skeleton_is_skipped_for_one_that_built_it(self):
        self.gpu["capabilities"]["methods"] = {
            "measure.trt_latency": {"operation": "measure", "schema": {}, "defaults": {}, "built": True}
        }
        # deploy comes first in config order and is the default image, yet its method is a skeleton
        offers = Offers.from_documents(
            {"deploy": self.deploy, "gpu": self.gpu}, routing("deploy", ("deploy", "gpu"))
        )
        self.assertEqual(offers.image_for(job("measure", method="trt_latency")), "gpu")

    def test_an_override_does_not_route_to_a_skeleton(self):
        offers = Offers.from_documents(
            {"deploy": self.deploy}, routing("deploy", ("deploy",), {"measure": "deploy"})
        )
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(job("measure", method="trt_latency"))
        self.assertEqual(raised.exception.code, "no_image_for_operation")

    def test_nothing_else_offering_it_names_the_skeleton_as_the_reason(self):
        offers = self.offers(deploy=self.deploy, cpu=document(("probe",)))
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(job("measure", method="trt_latency"))
        error = raised.exception
        self.assertEqual(error.code, "no_image_for_operation")
        self.assertIn("measure.trt_latency is registered but not built", error.message)
        self.assertIn("deploy", error.message)
        self.assertEqual(list(error.detail["not_built"]), ["deploy"])

    def test_a_method_no_image_lists_names_no_skeleton(self):
        offers = self.offers(deploy=self.deploy)
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(job("compile", method="openvino"))
        self.assertNotIn("not built", raised.exception.message)
        self.assertEqual(list(raised.exception.detail["not_built"]), [])

    def test_a_job_without_a_method_ignores_the_marks(self):
        offers = self.offers(deploy=self.deploy)
        self.assertEqual(offers.image_for(job("measure")), "deploy")


class MissingTests(unittest.TestCase):
    def setUp(self):
        self.offers = Offers.from_documents(
            {"gpu": document(("train", "predict", "snapshot"))}, routing(order=("gpu",))
        )

    def test_the_step_types_no_image_offers(self):
        workflow = {
            "baseline": [{"step": "train"}],
            "round": [{"step": "predict"}, {"step": "evaluate"}],
            "final": [{"step": "evaluate"}, {"step": "keep_best"}],
            "gate": [{"step": "check_deployment"}],
        }
        # evaluate (operation evaluate) and check_deployment (measure) are offered by no document;
        # keep_best spends no operation
        self.assertEqual(tuple(self.offers.unoffered(workflow)), ("check_deployment", "evaluate"))

    def test_every_step_offered_is_empty(self):
        workflow = {"baseline": [{"step": "train"}], "round": [], "final": [{"step": "predict"}]}
        self.assertEqual(tuple(self.offers.unoffered(workflow)), ())


class CapabilityOffersTests(unittest.TestCase):
    """``{capability: name, of: bound_model}`` build entries check the joined
    ``capabilities.provides`` of the configured images (``Offers.provides`` /
    ``unprovided_capabilities``)."""

    @staticmethod
    def offers(provides):
        document = {"operations": {"mine": 1}, "capabilities": {"provides": provides}}
        return Offers.from_documents({"gpu": document}, routing(order=("gpu",)))

    @staticmethod
    def installed_with(step):
        gear = {"name": "g", "title": "G"}
        return install_declarations(
            Declarations.model_validate(
                {"gears": {"g": {"gear": gear, "steps": {"capable": step}}}}
            )
        )

    def test_provides_joins_the_described_entries(self):
        provides = {"score": {"operation": "score", "bound": "model",
                              "request": "khai/mining-score-request@1",
                              "gives": "khai/mining-scores@1"}}
        offers = self.offers(provides)
        self.assertEqual(offers.provides()["score"]["operation"], "score")
        self.assertEqual(offers.provides()["score"]["image"], "gpu")

    def test_a_declared_entry_naming_an_unprovided_capability(self):
        step = {
            "kind": "checker", "operation": None, "summary": "s",
            "build": [{"capability": "score", "of": "bound_model", "request": {}}],
        }
        workflow = {"round": [{"step": "capable"}]}
        with self.installed_with(step):
            self.assertEqual(
                self.offers({}).unprovided_capabilities(workflow), {"capable": "score"}
            )
            offers = self.offers({"score": {"operation": "score", "bound": "model"}})
            self.assertEqual(offers.unprovided_capabilities(workflow), {})
            self.assertEqual(
                offers.unprovided_capabilities({"round": [{"step": "other"}]}), {}
            )

    def test_an_entry_binding_the_engine_capability_needs_no_provides(self):
        step = {
            "kind": "checker", "operation": None, "summary": "s",
            "build": [{"capability": "evaluate_predictions", "of": "task", "request": {}}],
        }
        workflow = {"round": [{"step": "capable"}]}
        with self.installed_with(step):
            # of: task resolves to the engine's own component — every image runs it,
            # so no configured image's provides is needed.
            self.assertEqual(
                self.offers({}).unprovided_capabilities(workflow), {}
            )


def declaring(**entries):
    """A describe document whose ``capabilities.gears`` is ``entries`` (entry name -> entry)."""
    return {"operations": {}, "capabilities": {"gears": entries}}


def home(name, **declared):
    """The ``capabilities.gears`` entry of gear ``name``'s home repo (it carries ``gear.yaml``)."""
    return {"gear": {"name": name, "title": name}, **declared}


STEP = {"kind": "checker", "operation": None, "summary": "A step."}
COMPONENT = {"operation": "profile", "summary": "A component.",
             "request": {"type": "object"}, "result": {"type": "object"}}
# (what two images declare, the first image's entries, the second image's entries, the message)
DECLARED_TWICE = [
    ("a step type",
     {"a_gear": home("a_gear", steps={"probe": STEP})},
     {"b_gear": home("b_gear", steps={"probe": STEP})},
     "Step type 'probe' is declared by two images: first and second"),
    ("a workflow id",
     {"a_gear": home("a_gear", workflows={"flow": {"id": "flow"}})},
     {"b_gear": home("b_gear", workflows={"flow": {"id": "flow"}})},
     "Workflow 'flow' is declared by two images: first and second"),
    ("a component",
     {"a_gear": home("a_gear", components={"toy.count": COMPONENT})},
     {"b_gear": home("b_gear", components={"toy.count": COMPONENT})},
     "Component 'toy.count' is declared by two images: first and second"),
    ("the gear.yaml of one gear",
     {"a_gear": home("a_gear")},
     {"a_gear": home("a_gear")},
     "The gear.yaml of gear 'a_gear' is declared by two images: first and second"),
]


class OneRepoOneDeclarationTests(unittest.TestCase):
    """An image describes only its own repo's declarations (spec 4.2, rules 3 and 4): ``Offers``
    refuses a name two images declare, naming both, and joins the rest."""

    @staticmethod
    def offers(first, second):
        documents = {"first": declaring(**first), "second": declaring(**second)}
        return Offers.from_documents(documents, routing(order=("first", "second")))

    def test_a_name_two_images_declare_is_refused_naming_both(self):
        for what, first, second, message in DECLARED_TWICE:
            offers = self.offers(first, second)
            for read in (offers.declarations, offers.step_types, offers.workflows, offers.components):
                with self.subTest(what, read=read.__name__):
                    with self.assertRaises(ValidationError) as caught:
                        read()
                    self.assertEqual(caught.exception.code, DUPLICATE_DECLARATION)
                    self.assertIn(message, str(caught.exception))
                    self.assertEqual(list(caught.exception.info.details["images"]), ["first", "second"])
                    self.assertIn("KHAI_DECLARES", str(caught.exception))

    def test_one_image_declaring_a_name_in_two_entries_is_not_an_image_conflict(self):
        both = {"a_gear": home("a_gear", steps={"probe": STEP}),
                "b_gear": home("b_gear", steps={"probe": STEP})}
        offers = self.offers(both, {})
        self.assertEqual(offers.step_types()["probe"]["image"], "first")
        with self.assertRaisesRegex(ValueError, "defined twice"):  # the catalog's own check
            offers.declarations().step_types()

    def test_a_second_image_of_a_gear_adds_its_step_types_and_components(self):
        # the home repo's document and the document of a repo that is only an image of the gear
        # (no gear.yaml: filed under its stack, each step type naming its gear)
        offers = self.offers(
            {"a_gear": home("a_gear", steps={"probe": STEP}, workflows={"flow": {"id": "flow"}})},
            {"second_stack": {"gear": None, "steps": {"measure": {**STEP, "gear": "a_gear"}},
                              "components": {"toy.count": COMPONENT}}},
        )
        types = offers.step_types()
        self.assertEqual({name: (entry["gear"], entry["image"]) for name, entry in types.items()},
                         {"probe": ("a_gear", "first"), "measure": ("a_gear", "second")})
        self.assertEqual(offers.components(),
                         {"toy.count": {"image": "second", "entry": COMPONENT}})
        declared = offers.declarations()
        # and the engine's
        self.assertEqual(sorted(declared.step_types()),
                         ["evaluate_predictions", "measure", "probe", "read_source", "run_code"])
        self.assertEqual(declared.step_types()["measure"][0], "a_gear")
        self.assertEqual(sorted(declared.components()),
                         ["khai.code.run", "khai.score.predictions", "khai.source.read", "toy.count"])

    def test_an_image_filed_under_a_gears_name_joins_the_homes_entry(self):
        offers = self.offers(
            {"a_gear": home("a_gear", steps={"probe": STEP})},
            {"a_gear": {"gear": None, "steps": {"measure": {**STEP, "gear": "a_gear"}}}},
        )
        entry = offers.declarations().gears["a_gear"]
        self.assertEqual((entry.gear.name, sorted(entry.steps)), ("a_gear", ["measure", "probe"]))


class DescribedOnceTests(unittest.TestCase):
    """The shipped images' real documents: each describes its own repo's declarations only."""

    @classmethod
    def setUpClass(cls):
        cls.documents = {
            key: json.loads((FIXTURES / f"{key}.json").read_text())
            for key in ("pytorch", "data_services", "deploy", "automl")
        }

    def gears(self, key):
        return self.documents[key]["capabilities"]["gears"]

    def test_the_pytorch_document_carries_the_model_gear_only(self):
        # the image runs the model stack only and declares nothing of the data gear
        self.assertEqual(sorted(self.gears("pytorch")), ["model_gear"])
        self.assertEqual(sorted(self.documents["pytorch"]["capabilities"]["stacks"]),
                         ["model"])
        self.assertEqual(sorted(self.gears("data_services")), ["data_gear"])
        self.assertEqual(sorted(self.gears("data_services")["data_gear"]["workflows"]),
                         ["deft", "deft_mining"])

    def test_the_deploy_document_is_an_image_of_the_model_gear(self):
        # no gear.yaml: filed under its stack, every step type naming its gear
        entry = self.gears("deploy")["deploy"]
        self.assertIsNone(entry["gear"])
        self.assertEqual(entry["workflows"], {})
        self.assertEqual({spec["gear"] for spec in entry["steps"].values()}, {"model_gear"})

    def test_the_four_documents_join_without_a_duplicate(self):
        offers = Offers.from_documents(
            self.documents, ImageRouting("pytorch", tuple(self.documents), {})
        )
        images = {entry["image"] for entry in offers.step_types().values()}
        self.assertEqual(images, set(self.documents))
        declared = offers.declarations()
        self.assertEqual(sorted(declared.gears), ["data_gear", "deploy", "hpo_gear", "model_gear"])
        # the engine's run_code, read_source and evaluate_predictions
        self.assertEqual(len(declared.step_types()), len(offers.step_types()) + 3)


class ConfiguredAndFillTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.images = {
            "a": "registry/a@sha256:" + "a" * 64,
            "b": "registry/b@sha256:" + "b" * 64,
            "c": "registry/c@sha256:" + "c" * 64,
        }
        self.execution = SimpleNamespace(
            images=self.images, default_image="a", operation_images={}, root=self.root / "compute"
        )

    def test_configured_reads_the_store_and_names_the_undescribed(self):
        store = DescribeStore(self.execution.root)
        store.save("a" * 64, described(document(("train",), models=["m"])))
        offers = Offers.configured(self.execution)
        self.assertEqual(offers.undescribed, ("b", "c"))
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(job("train", model="m", pack="m"))
        self.assertEqual(raised.exception.code, "undescribed_image")
        store.save("b" * 64, described(document(("train",), models=["m"])))
        store.save("c" * 64, described(document(("train",), models=["m"])))
        self.assertEqual(Offers.configured(self.execution).image_for(job("train", model="m", pack="m")), "a")

    def test_cached_document_must_still_match_the_current_host(self):
        store = DescribeStore(self.execution.root)
        old = described(document(("train",)))
        old["capabilities"]["versions"]["cv_contract"] = HOST.cv_contract + 1
        store.save("a" * 64, old)
        with self.assertRaises(ValidationError) as raised:
            Offers.configured(self.execution)
        self.assertEqual(raised.exception.code, "image_contract_mismatch")
        self.assertEqual(raised.exception.detail["images"][0]["image"], "a")
        self.assertEqual(store.load("a" * 64), old)

    def test_fill_stores_what_the_site_describes_and_reports_the_rest(self):
        documents = {
            "a": described(document(("train",), models=["m"])),
            "b": described(document(("probe",))),
        }
        calls = []

        def describe_image(plan_project, image_key):
            calls.append(image_key)
            return documents.get(image_key)

        site = SimpleNamespace(
            execution=SimpleNamespace(images=self.images), describe_image=describe_image
        )
        store = DescribeStore(self.execution.root)
        missing = fill(store, site, plan_project=None)
        self.assertEqual(missing, ["c"])
        self.assertEqual(sorted(calls), ["a", "b", "c"])
        self.assertEqual(store.load("a" * 64), documents["a"])
        self.assertEqual(store.load("b" * 64), documents["b"])
        self.assertIsNone(store.load("c" * 64))
        # a second fill asks only for what is still missing
        calls.clear()
        self.assertEqual(fill(store, site, plan_project=None), ["c"])
        self.assertEqual(calls, ["c"])

    def test_fill_describes_the_lacking_images_at_the_same_time(self):
        """The lacking images' describe Jobs run concurrently (one container each), each image
        fetched once; the ``missing`` answer keeps the configured images' order."""
        documents = {
            "a": described(document(("train",), models=["m"])),
            "b": described(document(("probe",))),
        }
        calls = []
        lock = threading.Lock()
        running = peak = 0

        def describe_image(plan_project, image_key):
            nonlocal running, peak
            calls.append(image_key)
            with lock:
                running += 1
                peak = max(peak, running)
            try:
                time.sleep(0.05)
                return documents.get(image_key)
            finally:
                with lock:
                    running -= 1

        site = SimpleNamespace(
            execution=SimpleNamespace(images=self.images), describe_image=describe_image
        )
        store = DescribeStore(self.execution.root)
        missing = fill(store, site, plan_project=None)
        self.assertEqual(sorted(calls), ["a", "b", "c"])  # each image fetched exactly once
        self.assertEqual(peak, 3)  # a sequential fill would peak at one
        self.assertEqual(missing, ["c"])
        self.assertEqual(store.load("a" * 64), documents["a"])
        self.assertEqual(store.load("b" * 64), documents["b"])

    def test_fill_refuses_a_document_whose_contract_differs_and_stores_nothing(self):
        """A fetched document ``check_image`` refuses is not stored; the fill goes on to the other
        images, then fails ``image_contract_mismatch`` naming each refused image."""
        mismatched = described(document(("train",), models=["m"]))
        mismatched["container_contract"] = HOST.container_contract + 1
        documents = {
            "a": mismatched,
            "b": described(document(("probe",))),
        }

        def describe_image(plan_project, image_key):
            return documents.get(image_key)

        site = SimpleNamespace(
            execution=SimpleNamespace(images=self.images), describe_image=describe_image
        )
        store = DescribeStore(self.execution.root)
        with self.assertRaises(ValidationError) as raised:
            fill(store, site, plan_project=None)
        self.assertEqual(raised.exception.code, "image_contract_mismatch")
        self.assertIn("a", raised.exception.message)
        self.assertIn(IMAGE_REMEDIATION, raised.exception.message)
        self.assertEqual(
            [entry["image"] for entry in raised.exception.detail["images"]], ["a"]
        )
        self.assertIsNone(store.load("a" * 64))  # the refused document was not stored
        self.assertEqual(store.load("b" * 64), documents["b"])  # the others still filled

    def test_fill_refuses_a_document_that_does_not_say_its_versions(self):
        documents = {"a": document(("train",), models=["m"])}  # no container_contract, no versions

        def describe_image(plan_project, image_key):
            return documents.get(image_key)

        site = SimpleNamespace(
            execution=SimpleNamespace(images=self.images), describe_image=describe_image
        )
        store = DescribeStore(self.execution.root)
        with self.assertRaises(ValidationError) as raised:
            fill(store, site, plan_project=None)
        self.assertEqual(raised.exception.code, "image_contract_mismatch")
        self.assertIn("a", raised.exception.message)
        self.assertIsNone(store.load("a" * 64))


def catalog_document(operations, models=None):
    """A describe document whose ``capabilities.catalog`` offers ``models``: ``{model: manifest}``
    with ``operations`` the model's declared list."""
    models = models or {}
    return {
        "operations": {operation: 1 for operation in operations},
        "capabilities": {
            "models": list(models),
            "stacks": {},
            "catalog": {
                model: {"id": model, "operations": list(ops)}
                for model, ops in models.items()
            },
        },
    }


class JoinedCatalogTests(unittest.TestCase):
    """``Offers.models``/``model``: the join of the configured images' ``capabilities.catalog`` — a
    model several images offer keeps the first image's manifest with the union of operations."""

    def test_a_model_two_images_offer_unions_their_operations(self):
        offers = Offers.from_documents(
            {
                "gpu": catalog_document(
                    ("predict", "evaluate"), {"toy": ["predict", "evaluate"], "solo": ["predict"]}
                ),
                "cpu": catalog_document(
                    ("predict",), {"toy": ["evaluate", "train"], "other": ["train"]}
                ),
            },
            routing(order=("gpu", "cpu")),
        )
        models = offers.models()
        self.assertEqual(sorted(models), ["other", "solo", "toy"])
        # first-seen order: gpu's list, then cpu's new entries
        self.assertEqual(models["toy"]["operations"], ["predict", "evaluate", "train"])
        self.assertEqual(models["solo"]["operations"], ["predict"])
        self.assertEqual(models["other"]["operations"], ["train"])
        self.assertEqual(offers.model("toy")["id"], "toy")

    def test_a_model_every_image_declares_identically_keeps_its_manifest(self):
        manifest = {"id": "toy", "operations": ["predict", "evaluate"], "title": "Toy"}
        document = {
            "operations": {"predict": 1},
            "capabilities": {"models": [], "stacks": {}, "catalog": {"toy": manifest}},
        }
        offers = Offers.from_documents(
            {"a": document, "b": document}, routing(order=("a", "b"))
        )
        self.assertEqual(offers.models()["toy"], manifest)

    def test_a_model_no_image_offers_is_unknown_model(self):
        offers = Offers.from_documents(
            {"gpu": catalog_document(("predict",), {"toy": ["predict"]})},
            routing(order=("gpu",)),
        )
        with self.assertRaises(ValidationError) as raised:
            offers.model("missing")
        self.assertEqual(raised.exception.code, "unknown_model")
        self.assertIn("toy", raised.exception.message)

    def test_the_real_documents_join_the_shipped_models(self):
        documents = {
            key: json.loads((FIXTURES / f"{key}.json").read_text())
            for key in ("pytorch", "data_services", "deploy")
        }
        offers = Offers.from_documents(documents, ImageRouting("pytorch", IMAGE_ORDER, {}))
        models = offers.models()
        self.assertEqual(
            sorted(models),
            ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", MODEL],
        )
        self.assertEqual(
            models[MODEL]["operations"],
            ["predict", "evaluate", "train", "embed", "score", "infer", "export"],
        )
        self.assertEqual(models[MODEL]["tasks"], ["embedding.retrieval.v1"])

    def test_a_document_without_a_catalog_offers_no_models(self):
        offers = Offers.from_documents(
            {"gpu": document(("train",), models=["toy"])}, routing(order=("gpu",))
        )
        self.assertEqual(offers.models(), {})
        with self.assertRaises(ValidationError):
            offers.model("toy")


class ParsedCacheTests(unittest.TestCase):
    """``_PARSED`` (DESIGN §7.3): the joins and the ``Declarations`` a describe set parses into are
    built once per process keyed by the tuple of the documents' sha256; a changed document hashes
    differently and rebuilds."""

    def setUp(self):
        offers_module._PARSED.clear()

    def test_an_unchanged_set_serves_the_parsed_views_from_the_cache(self):
        document = {
            "capabilities": {
                "gears": {"toy_gear": {"gear": {"name": "toy_gear", "title": "Toy"}}}
            }
        }
        first = Offers.from_documents({"gpu": document}, routing(order=("gpu",)))
        second = Offers.from_documents(
            {"gpu": json.loads(json.dumps(document))}, routing(order=("gpu",))
        )
        self.assertIs(first.declarations(), second.declarations())
        self.assertIs(first.declarations(), first.declarations())

    def test_a_changed_document_rebuilds(self):
        def gear_document(title):
            return {
                "capabilities": {
                    "gears": {"toy_gear": {"gear": {"name": "toy_gear", "title": title}}}
                }
            }

        first = Offers.from_documents({"gpu": gear_document("one")}, routing(order=("gpu",)))
        second = Offers.from_documents({"gpu": gear_document("two")}, routing(order=("gpu",)))
        self.assertIsNot(first.declarations(), second.declarations())
        self.assertEqual(first.gears()["toy_gear"]["title"], "one")
        self.assertEqual(second.gears()["toy_gear"]["title"], "two")

    def test_the_cached_join_survives_the_caller_keeping_what_it_got(self):
        document = catalog_document(("predict",), {"toy": ["predict"]})
        offers = Offers.from_documents({"gpu": document}, routing(order=("gpu",)))
        kept = offers.models()
        kept["toy"]["operations"].append("caller_mutation")
        self.assertEqual(offers.models()["toy"]["operations"], ["predict"])


def methods_document(methods):
    """A describe document whose ``capabilities.methods`` declares ``{key: entry}``."""
    return {
        "operations": {"mine": 1},
        "capabilities": {
            "models": [],
            "stacks": {},
            "methods": {
                key: {"operation": "mine", "schema": {"title": key}, "defaults": {}}
                | (entry if isinstance(entry, dict) else {})
                for key, entry in methods.items()
            },
        },
    }


class DeclaredGearsTests(unittest.TestCase):
    """``Offers.gears``/``gear``: each declared gear's ``gear.yaml`` by name — the first image in
    config order declaring a gear wins, and an entry without a ``gear.yaml`` is no gear."""

    def offers(self):
        result = {"type": "object", "required": ["rounds"]}
        first = {"name": "a_gear", "title": "A", "decisions": {}, "result": result}
        documents = {
            "gpu": {"capabilities": {"gears": {"a_gear": {"gear": first}, "stack": {"gear": None}}}},
            "cpu": {
                "capabilities": {
                    "gears": {
                        "b_gear": {"gear": {"name": "b_gear", "title": "B"}},
                    }
                }
            },
        }
        return Offers.from_documents(documents, routing(order=("gpu", "cpu"))), result

    def test_gears_join_across_images(self):
        offers, result = self.offers()

        self.assertEqual(sorted(offers.gears()), ["a_gear", "b_gear"])
        self.assertEqual(offers.gear("a_gear")["title"], "A")
        self.assertEqual(offers.gear("a_gear")["result"], result)
        self.assertNotIn("result", offers.gear("b_gear"))

    def test_an_undeclared_gear_is_unknown(self):
        offers, _ = self.offers()

        with self.assertRaises(ValidationError) as refused:
            offers.gear("stack")

        self.assertEqual(refused.exception.code, "unknown_id")
        self.assertIn("a_gear, b_gear", refused.exception.message)

    def test_the_shipped_images_declare_their_gears(self):
        self.assertEqual(sorted(fixture_offers().gears()), ["data_gear", "hpo_gear", "model_gear"])


class JoinedMethodsTests(unittest.TestCase):
    """``Offers.methods``/``method``: the join of the configured images' ``capabilities.methods`` —
    the first image in config order declaring a method wins (a params contract cannot union)."""

    def test_methods_join_and_the_first_image_wins(self):
        offers = Offers.from_documents(
            {
                "gpu": methods_document({
                    "mining.hybrid_mining": {"defaults": {"a": 1}},
                    "mining.knn_embedding": {},
                }),
                "cpu": methods_document({
                    "mining.hybrid_mining": {"defaults": {"a": 2}},
                    "mining.other": {},
                }),
            },
            routing(order=("gpu", "cpu")),
        )
        methods = offers.methods()
        self.assertEqual(sorted(methods), ["mining.hybrid_mining", "mining.knn_embedding", "mining.other"])
        self.assertEqual(methods["mining.hybrid_mining"]["defaults"], {"a": 1})
        self.assertEqual(methods["mining.hybrid_mining"]["operation"], "mine")
        self.assertEqual(offers.method("mining.other")["schema"], {"title": "mining.other"})

    def test_an_undescribed_image_contributes_no_methods(self):
        offers = Offers.from_documents(
            {"gpu": methods_document({"mining.knn_embedding": {}})},
            routing(order=("gpu", "cpu")),
        )
        self.assertEqual(sorted(offers.methods()), ["mining.knn_embedding"])

    def test_a_method_no_image_declares_is_unknown_method(self):
        offers = Offers.from_documents(
            {"gpu": methods_document({"mining.knn_embedding": {}})},
            routing(order=("gpu",)),
        )
        with self.assertRaises(ValidationError) as raised:
            offers.method("mining.missing")
        self.assertEqual(raised.exception.code, "unknown_method")
        self.assertIn("mining.knn_embedding", raised.exception.message)

    def test_a_document_without_methods_offers_none(self):
        offers = Offers.from_documents(
            {"gpu": document(("mine",), models=["toy"])}, routing(order=("gpu",))
        )
        self.assertEqual(offers.methods(), {})
        with self.assertRaises(ValidationError):
            offers.method("mining.knn_embedding")


class GoldenRoutingTests(unittest.TestCase):
    """The three shipped images' real describe documents route every operation to the image that
    offers it — ``measure`` by its method — with no override needed (``operation_images`` emptied):
    what only a model can do (``predict``, ``embed``, ``score`` ...) to the pytorch image, what reads
    saved files (``analyze``, ``mine``, ``select``, ``pseudo_label``) to the data image. A row whose
    method the documents mark ``built: false`` (a registered skeleton) routes nowhere: the refusal
    names the method and its image."""

    @classmethod
    def setUpClass(cls):
        cls.documents = {
            key: json.loads((FIXTURES / f"{key}.json").read_text())
            for key in ("pytorch", "data_services", "deploy")
        }

    def offers(self, overrides):
        return Offers.from_documents(
            self.documents,
            ImageRouting("pytorch", IMAGE_ORDER, overrides),
        )

    @staticmethod
    def golden_job(operation, method=None, bound=False, model=MODEL):
        return job(
            operation,
            method=method,
            model=model if bound or operation == "analyze" else "",
            pack=model if bound else "",  # the image's built-in pack of the model
        )

    # operation -> (the table's image, the Job's method, bound to the pack)
    ROWS = {
        "analyze": ("data_services", "task_metrics", False),
        "check_disjoint": ("data_services", None, False),
        "check_embeddings": ("data_services", None, False),
        "compile": ("deploy", "tensorrt", False),
        "distill": ("pytorch", "logit_kd", True),
        "evaluate": ("pytorch", None, True),
        "export": ("pytorch", None, True),
        "embed": ("pytorch", None, True),
        "mine": ("data_services", "knn_embedding", False),
        "predict": ("pytorch", None, True),
        "probe": ("data_services", None, False),
        "profile": ("data_services", None, False),
        "pseudo_label": ("data_services", "model_pseudo_label", False),
        "quantize": ("pytorch", "ptq_int8", True),
        "score": ("pytorch", None, True),
        "select": ("data_services", "hybrid_mining", False),
        "snapshot": ("data_services", None, False),
        "train": ("pytorch", None, True),
    }

    # the rows whose method is a registered skeleton in its image (``built: false``)
    NOT_BUILT = {"distill": "distill.logit_kd"}

    def assert_routes(self, offers, request, expected):
        self.assertEqual(offers.image_for(request), expected)

    def assert_not_built(self, offers, request, method_key, image):
        """``request`` routes nowhere because ``image`` registers ``method_key`` without having built it."""
        with self.assertRaises(ValidationError) as raised:
            offers.image_for(request)
        error = raised.exception
        self.assertEqual(error.code, "no_image_for_operation")
        self.assertIn(f"{method_key} is registered but not built", error.message)
        self.assertEqual(list(error.detail["not_built"]), [image])

    def assert_rows(self, offers):
        for operation, (expected, method, bound) in self.ROWS.items():
            request = self.golden_job(operation, method, bound)
            with self.subTest(operation=operation):
                if operation in self.NOT_BUILT:
                    self.assert_not_built(offers, request, self.NOT_BUILT[operation], expected)
                else:
                    self.assert_routes(offers, request, expected)

    def test_every_row_of_the_base_table_routes_to_its_image(self):
        self.assert_rows(self.offers(BASE_TABLE))

    def test_measure_is_routed_by_its_method(self):
        offers = self.offers(BASE_TABLE)
        # the deployment checker's measure Job is packless (no binding)
        self.assert_routes(offers, job("measure", method="local_gpu"), "pytorch")
        self.assert_routes(offers, job("measure", method="trt_latency"), "deploy")
        self.assert_routes(offers, job("measure", method="trt_accuracy"), "deploy")

    def test_the_built_compile_method_routes_to_the_deploy_image(self):
        document = self.documents["deploy"]["capabilities"]["methods"]
        self.assertIs(document["compile.tensorrt"]["built"], True)
        self.assert_routes(self.offers({}), job("compile", method="tensorrt"), "deploy")

    def test_the_built_in_config_routes_by_the_documents_alone(self):
        """The shipped config keeps the image order and default and no ``operation_images``: no
        operation of its images is a tie the documents leave open."""
        execution = json.loads(BUILT_IN_CONFIG.read_text())["gears"]["data"]["execution"]
        self.assertEqual((tuple(execution["images"]), execution["default_image"]), (IMAGE_ORDER, "pytorch"))
        self.assertNotIn("operation_images", execution)

    def test_no_override_is_needed_for_any_row(self):
        """With ``operation_images`` emptied every row still routes to the table's image: the
        documents prove no override necessary (``measure`` included, by method)."""
        offers = self.offers({})
        self.assert_rows(offers)
        self.assert_routes(offers, job("measure", method="local_gpu"), "pytorch")
        self.assert_routes(offers, job("measure", method="trt_latency"), "deploy")

    def test_a_pack_no_image_has_built_in_routes_like_the_built_in_one(self):
        """A site's own pack (``tiny-referring``: in no image's ``capabilities.models``) runs where
        the built-in model's Jobs of the same operation and method do — refused where they are."""
        offers = self.offers({})
        for operation, (expected, method, bound) in self.ROWS.items():
            if not bound:
                continue
            with self.subTest(operation=operation):
                own = job(operation, method=method, model=OWN_MODEL, pack=OWN_PACK)
                if operation in self.NOT_BUILT:
                    self.assert_not_built(offers, own, self.NOT_BUILT[operation], expected)
                else:
                    self.assertEqual(offers.image_for(own), expected)
        for method, expected in (("trt_latency", "deploy"), ("local_gpu", "pytorch")):
            with self.subTest(method=method):
                own = job("measure", method=method, model=OWN_MODEL, pack=OWN_PACK)
                self.assertEqual(offers.image_for(own), expected)

    def test_a_built_in_model_no_image_has_is_refused_naming_it(self):
        with self.assertRaises(ValidationError) as raised:
            self.offers({}).image_for(job("evaluate", model=OWN_MODEL, pack=OWN_MODEL))
        self.assertEqual(raised.exception.code, "no_image_for_operation")
        self.assertIn(OWN_MODEL, raised.exception.message)

    def test_a_step_no_image_offers_is_missing(self):
        offers = self.offers({})
        workflow = {"baseline": [{"step": "train"}], "round": [{"step": "augment"}]}
        self.assertEqual(tuple(offers.unoffered(workflow)), ("augment",))


class ImageCompatibilityTests(unittest.TestCase):
    """The image check refuses an image whose container contract or CV contract major differs from
    the host's (``offers.check.check_image``)."""

    def described(self, container=HOST.container_contract, cv=CV_CONTRACT, plugins=None):
        return {
            "container_contract": container,
            "capabilities": {
                "versions": {"cv_contract": cv, "khai.core": "9.9"},
                "plugins": {"model": {"khai_api": host_api()}} if plugins is None else plugins,
            },
        }

    def test_a_matching_image_passes_and_reports_the_versions(self):
        result = check_image(self.described())
        self.assertTrue(result.ok)
        self.assertIn("khai.core 9.9", result.detail)  # reported, not compared: the contracts are
        labels = {
            Label.CONTAINER_CONTRACT.value: str(HOST.container_contract),
            Label.CV_CONTRACT.value: f"{CV_CONTRACT}.3",
            Label.CORE_VERSION.value: "0.1",
        }
        self.assertTrue(check_image(labels).ok)  # the image labels say the same

    def test_a_different_or_unknown_contract_major_is_refused_with_remediation(self):
        for image in (
            self.described(cv=CV_CONTRACT + 1),
            self.described(container=HOST.container_contract + 1),
            {"container_contract": HOST.container_contract},
            {},
        ):
            with self.subTest(image=image):
                result = check_image(image)
                self.assertFalse(result.ok)
                self.assertEqual(result.remediation, IMAGE_REMEDIATION)

    def test_a_described_plugin_api_mismatch_is_refused_with_remediation(self):
        """A describe document whose plug-in declares different API majors fails the image check."""
        for plugins in (
            {"model": {"khai_api": {"op": host_api()["op"] + 1, "core": host_api()["core"]}}},
            {"model": {"khai_api": {"op": host_api()["op"], "core": host_api()["core"] + 1}}},
        ):
            with self.subTest(plugins=plugins):
                result = check_image(self.described(plugins=plugins))
                self.assertFalse(result.ok)
                self.assertEqual(result.name, "plugin_api")
                self.assertEqual(result.remediation, PLUGIN_REMEDIATION)
                self.assertIn("khai_api", result.detail)

    def test_a_describe_document_without_plugin_apis_is_refused(self):
        """An old document (no ``capabilities.plugins``) is refused: every image is rebuilt."""
        result = check_image(self.described(plugins={}))
        self.assertFalse(result.ok)
        self.assertEqual(result.remediation, PLUGIN_REMEDIATION)

    def test_refuse_incompatible_reports_api_major_mismatch(self):
        """A plug-in refusal reaches the store fill as ``api_major_mismatch``."""
        check = check_image(self.described(plugins={"model": {"khai_api": {"op": 99, "core": 2}}}))
        self.assertFalse(check.ok)
        with self.assertRaises(ValidationError) as raised:
            refuse_incompatible([("img:tag", check)])
        self.assertEqual(raised.exception.code, "api_major_mismatch")


class TaskMetricScorerJoinsTests(unittest.TestCase):
    """``capabilities.tasks`` / ``capabilities.metrics`` / ``capabilities.scoring`` join over the
    described images' documents: one id under two digests is a digest-conflict refusal naming the
    images and both digests."""

    def documents(self, **capabilities):
        return {
            key: {"operations": {}, "capabilities": entries}
            for key, entries in capabilities.items()
        }

    def offers(self, documents):
        return Offers.from_documents(documents, routing(order=tuple(documents)))

    def test_tasks_join_the_described_contracts_by_id(self):
        offers = synthetic_offers()
        tasks = offers.tasks()
        self.assertEqual(list(tasks), ["toy.detection.v1"])  # the model image's one task
        entry = tasks["toy.detection.v1"]
        self.assertEqual(entry["image"], "model")
        self.assertEqual(entry["contract"]["id"], "toy.detection.v1")
        self.assertEqual(len(entry["sha256"]), 64)
        profiles = task_profiles(offers)
        self.assertEqual(profiles["toy.detection.v1"].id, "toy.detection.v1")

    def test_metrics_join_task_and_gear_definitions_by_id(self):
        metrics = synthetic_offers().metrics()
        # the task metric the model image publishes, and the deploy image's system metric
        self.assertEqual(metrics["toy_ap"]["image"], "model")
        self.assertEqual(metrics["toy_ap"]["definition"]["direction"], "maximize")
        self.assertEqual(metrics["toy_latency_ms"]["image"], "deploy")
        self.assertEqual(metrics["toy_latency_ms"]["definition"]["concern"], "system")

    def test_scorers_join_the_registered_entries_by_task(self):
        scorers = synthetic_offers().scorers()
        self.assertEqual(list(scorers), ["toy.detection.v1"])
        entry = scorers["toy.detection.v1"]
        self.assertEqual(entry["image"], "model")
        self.assertEqual(entry["scorer"], "toy_scorers.detection:ToyScorer")
        self.assertEqual(len(entry["bundle"]), 64)

    def test_one_task_id_under_two_digests_is_a_task_digest_conflict(self):
        offers = self.offers(self.documents(
            first={"tasks": {"probe.task.v1": {"sha256": "a" * 64, "contract": {"id": "probe.task.v1"}}}},
            second={"tasks": {"probe.task.v1": {"sha256": "b" * 64, "contract": {"id": "probe.task.v1"}}}},
        ))
        with self.assertRaises(ValidationError) as caught:
            offers.tasks()
        self.assertEqual(caught.exception.code, "task_digest_conflict")
        self.assertIn("first", str(caught.exception))
        self.assertIn("second", str(caught.exception))
        self.assertEqual(
            list(caught.exception.info.details["digests"]), ["a" * 64, "b" * 64]
        )

    def test_one_task_id_under_the_same_digest_joins_once(self):
        entry = {"sha256": "a" * 64, "contract": {"id": "probe.task.v1"}}
        offers = self.offers(self.documents(
            first={"tasks": {"probe.task.v1": entry}},
            second={"tasks": {"probe.task.v1": dict(entry)}},
        ))
        self.assertEqual(offers.tasks()["probe.task.v1"]["image"], "first")

    def test_one_metric_id_under_two_digests_is_a_metric_digest_conflict(self):
        offers = self.offers(self.documents(
            first={"metrics": {"latency_ms": {"sha256": "a" * 64, "definition": {"id": "latency_ms"}}}},
            second={"metrics": {"latency_ms": {"sha256": "b" * 64, "definition": {"id": "latency_ms"}}}},
        ))
        with self.assertRaises(ValidationError) as caught:
            offers.metrics()
        self.assertEqual(caught.exception.code, "metric_digest_conflict")
        self.assertIn("latency_ms", str(caught.exception))
        self.assertEqual(
            list(caught.exception.info.details["images"]), ["first", "second"]
        )


class ScorerRuntimeRoutingTests(unittest.TestCase):
    """``capabilities.scorer_bundles`` / ``scorer_runtime`` join for ``evaluate_predictions``:
    the Job's image prefers a candidate whose published runtime runs the staged bundle."""

    BUNDLE = {
        "schema": "khai.scorer-bundle.v1", "files": {"s.py": "class S:\n    pass\n"},
        "entries": {"t.v1": "s:S"},
        "requires": {"python": "3.12", "numpy": ">=2,<3"}, "api": 1,
    }
    SHA = "c" * 64
    JOB = {"operation": "evaluate_predictions",
           "payload": {"options": {"request": {"task": "t.v1"}},
                       "scorer_bundle": {"sha256": SHA}}}

    def documents(self, **capabilities):
        return {
            key: {"operations": {"evaluate_predictions": 2}, "capabilities": entries}
            for key, entries in capabilities.items()
        }

    def offers(self, documents, order=None):
        return Offers.from_documents(
            documents, routing(order=order or tuple(documents)))

    def test_scorer_bundles_join_and_compatibility(self):
        runtime = {"python": "3.12.9", "numpy": "2.5.1", "api": 1}
        offers = self.offers(self.documents(
            gpu={"scorer_bundles": {self.SHA: self.BUNDLE}, "scorer_runtime": runtime},
            cpu={"scorer_bundles": {self.SHA: dict(self.BUNDLE)},
                 "scorer_runtime": {"python": "3.11.9", "numpy": "2.5.1", "api": 1}},
        ))
        self.assertEqual(offers.scorer_bundles()[self.SHA]["files"], self.BUNDLE["files"])
        self.assertTrue(offers.scorer_runtime_compatible("gpu", self.JOB))
        self.assertFalse(offers.scorer_runtime_compatible("cpu", self.JOB))

    def test_evaluate_predictions_prefers_a_compatible_image(self):
        runtime = {"python": "3.12.9", "numpy": "2.5.1", "api": 1}
        old = {"python": "3.9.0", "numpy": "1.26", "api": 1}
        documents = self.documents(
            cpu={"scorer_runtime": old},           # config order first, cannot run the bundle
            gpu={"scorer_bundles": {self.SHA: self.BUNDLE}, "scorer_runtime": runtime},
        )
        offers = self.offers(documents, order=("cpu", "gpu"))
        self.assertEqual(offers.image_for(self.JOB), "gpu")
        # among a subset the Job stays on the compatible image of the worker it was bound to
        self.assertEqual(offers.image_for(self.JOB, among=("gpu",)), "gpu")
        # a request without a staged bundle leaves every candidate eligible
        bare = {"operation": "evaluate_predictions", "payload": {}}
        self.assertEqual(offers.image_for(bare, among=("cpu", "gpu")), "cpu")
