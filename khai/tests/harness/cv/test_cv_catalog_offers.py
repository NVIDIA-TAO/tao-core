# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The catalog action over the site's joined describe catalog (``registries.packaged.model_manifests``
reading ``Offers.models``): the rows for siglip2-pas are the ones the packaged catalog produced —
``fixtures/siglip2_pas_catalog_rows.json`` was captured on the package's base commit with the reader
path. ``binding_digest`` is left out of the comparison, and ``scorer`` out of each metric's: they
sign the harness and the scoring package's sources, which this package changes by design. The
binding's ``component_binding_digest`` signs the model's configuration: it was recorded again when
the engine-build section left SigLIP2's configuration."""

import json
import tempfile
import unittest
from pathlib import Path

from describe_fixtures import declarations as fixture_declarations

from khai.core.cv.config.tuning import _default_space, configuration_space, tunable_fields
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.workflows.declarations import install
from khai.core.errors import ValidationError
from khai.harness.cv.context import CvContext
from khai.harness.cv.loop.session import load_site
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.catalog import entries
from khai.harness.cv.registries.models import BindingRequest, ModelRegistry, catalog_specs
from khai.harness.cv.registries.tasks import TaskRegistry
from khai.harness.cv.runner.compose import register_model
from khai.harness.cv.runner.engine.components import ComponentRegistry
from khai.harness.cv.runner.steps.checker import resolve_kpi
from khai.harness.cv.schema import digest

FIXTURES = Path(__file__).parent / "fixtures"
DESCRIBE = FIXTURES / "describe"
ROWS = json.loads((FIXTURES / "siglip2_pas_catalog_rows.json").read_text())
MODEL = "siglip2-pas"
BINDING = "pas"


def offers():
    """The three shipped images' real describe documents as one offers view."""
    documents = {
        key: json.loads((DESCRIBE / f"{key}.json").read_text())
        for key in ("pytorch", "data_services", "deploy")
    }
    return Offers.from_documents(
        documents,
        ImageRouting("pytorch", ("pytorch", "deploy", "data_services"), {}),
    )


def context(site_offers, bindings=None):
    """The site's context: the PAS binding over the catalog; ``site_offers`` switches the model and
    task registries to the joined describe catalog (``load_site``'s offers path). ``bindings``
    replaces the default PAS binding (the reader path's fixture models need their own)."""
    defaults = load_defaults()
    specs = catalog_specs(offers=site_offers) if site_offers is not None else catalog_specs()
    tasks = TaskRegistry(offers=site_offers) if site_offers is not None else TaskRegistry()
    models = ModelRegistry(specs, defaults=defaults)
    if bindings is None:
        bindings = [
            {
                "id": BINDING,
                "model": MODEL,
                "checkpoint": {
                    "uri": "s3://ckpt/pas.pt",
                    "sha256": digest("pas"),
                    "schema": "model-checkpoint",
                },
            }
        ]
    return CvContext(
        BindingCatalog(models, bindings, defaults=defaults),
        tasks=tasks,
        defaults=defaults,
        offers=site_offers,
    )


def siglip2_pas_rows(rows):
    """The rows that name siglip2-pas or its ``pas`` binding, minus the volatile digests:
    ``binding_digest`` signs the harness sources and ``scorer`` the scoring package's, which this
    package changes by design."""
    kept = [
        row
        for row in rows
        if row.get("id") in (MODEL, BINDING)
        or row.get("model") == MODEL
        or MODEL in (row.get("task_profiles") or [])
        or BINDING in (row.get("models") or [])
    ]

    def stripped(row):
        row = {key: value for key, value in row.items() if key != "binding_digest"}
        for metric in row.get("metrics") or ():
            metric.pop("scorer", None)
        return row

    return [stripped(row) for row in kept]


class JoinedCatalogRowsTests(unittest.TestCase):
    def test_the_offers_path_gives_the_base_rows_for_siglip2_pas(self):
        expected = json.loads(json.dumps(ROWS))
        [mining] = [row for row in expected if row.get("id") == "deft_mining"]
        self.assertEqual(mining["required_settings"], [])
        self.assertNotIn("selection_policy", mining["settings"])
        self.assertEqual(mining["settings"]["embedding_space"], {
            "$type": "text",
            "description": (
                "Artifact space for embedding mining; omit only when the staged snapshots share exactly one"
            ),
        })
        self.assertEqual(siglip2_pas_rows(entries(context(offers()))), expected)

    def test_the_reader_path_serves_the_installed_declarations(self):
        """Without a describe store the packaged catalog answers from the installed configuration
        declarations: the test tier's fixture models stand in for a gear package's ``config_package``
        (siglip2-pas itself is gear content — its reader-path rows need the gear installed, so the
        offers-path test above is the gear-free golden)."""
        rows = entries(context(None, bindings=[]))
        specs = {row.get("id") for row in rows if row.get("kind") == "model_specs"}
        self.assertTrue(specs, "the packaged fallback serves the installed declarations")
        self.assertNotIn(MODEL, specs)


class WorkflowGearRowsTests(unittest.TestCase):
    """A workflow's catalog row says which gears it needs: the gears its step types are part of
    (the base steps of a model are part of none)."""

    def test_a_workflow_row_names_the_gears_it_needs(self):
        rows = {
            row["id"]: row["gears"]
            for row in entries(context(offers()))
            if row["kind"] == "workflows"
        }
        self.assertEqual(rows["deft_mining"], ["data_gear"])  # and the model's base steps
        self.assertEqual(rows["compress"], ["model_gear"])  # steps of the pytorch and deploy images
        self.assertEqual(rows["train"], [])


class ConfigurationTests(unittest.TestCase):
    """``catalog_specs(offers=...)`` carries each model's ``capabilities.configurations`` entry on
    its spec: overrides validate against the document's schema and the HPO space built from the
    document equals the one the manifest's ``config_schema`` builds."""

    def _spec(self):
        return next(spec for spec in catalog_specs(offers=offers()) if spec.id == MODEL)

    def test_the_spec_carries_the_documents_configuration(self):
        spec = self._spec()
        self.assertEqual(spec.configuration, offers().configuration(MODEL))
        self.assertEqual(len(spec.configuration["tunable"]), 15)

    def test_an_override_outside_the_schema_is_refused_with_its_message(self):
        with self.assertRaisesRegex(ValueError, "Invalid siglip2-pas configuration"):
            self._spec().configure({"device": 123})

    def test_the_document_space_equals_the_manifest_space(self):
        spec = self._spec()
        self.assertEqual(
            configuration_space(spec.configuration).model_dump(mode="json"),
            _default_space(tunable_fields(spec.manifest["config_schema"])).model_dump(mode="json"),
        )


class SiteMethodDefaultsTests(unittest.TestCase):
    """``load_site`` checks the site's ``cv_defaults.methods`` overrides against the described
    contracts (``Offers.methods()``): a module no described image declares a method of and a
    value the contract's schema refuses are ``invalid_config``; a method no described contract
    declares keeps the built-in check."""

    def setUp(self):
        # ``load_site`` installs the offers' gear declarations process-wide; restore the fixtures'
        # so later tests in this process read the described catalog
        self.addCleanup(install, fixture_declarations())

    def _site(self, methods):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "site.json"
        path.write_text(
            json.dumps(
                {
                    "bindings": [],
                    "cv_defaults": {"methods": methods},
                }
            )
        )
        return path

    def _strict_offers(self):
        """The fixtures' contracts with ``mining.knn_embedding.top_k`` capped at 5 — stricter than
        khai.core's built-in check, so only the described contract refuses 6..∞."""
        documents = {
            key: json.loads((DESCRIBE / f"{key}.json").read_text())
            for key in ("pytorch", "data_services", "deploy", "automl")
        }
        schema = documents["data_services"]["capabilities"]["methods"]["mining.knn_embedding"][
            "schema"
        ]
        schema["properties"]["top_k"]["maximum"] = 5
        return Offers.from_documents(
            documents,
            ImageRouting("pytorch", ("data_services", "deploy", "pytorch", "automl"), {}),
        )

    def test_an_override_the_contract_refuses_is_invalid_config(self):
        site = self._site({"mining": {"knn_embedding": {"top_k": 10}}})
        with self.assertRaises(ValidationError) as caught:
            load_site(site, offers=self._strict_offers())
        self.assertEqual(caught.exception.code, "invalid_config")
        self.assertIn("methods.mining.knn_embedding", caught.exception.message)

    def test_a_valid_override_loads_its_value(self):
        site = self._site({"mining": {"knn_embedding": {"top_k": 3}}})
        context = load_site(site, offers=self._strict_offers())
        self.assertEqual(context.defaults["methods"]["mining"]["knn_embedding"]["top_k"], 3)

    def test_the_model_registry_checks_specs_against_the_offered_tasks(self):
        """``load_site`` gives the model registry the offers' task registry: the host declares no
        task packages itself (a deployment's ``default_tasks`` is empty), so a spec check against
        it fails every gear-published task profile."""
        context = load_site(self._site({}), offers=offers())
        self.assertIs(context.models.tasks, context.tasks)
        self.assertEqual(context.models.get(MODEL).task_profile, "embedding.retrieval.v1")

    def test_a_binding_carries_the_task_registry_it_was_checked_against(self):
        """The session path resolves a run's KPI and metrics schema against the binding's own
        registry: ``default_tasks`` is empty on a host, so reading it fails every gear-published
        task (the GPU check's export stage died ``unknown_task`` there)."""
        context = load_site(self._site({}), offers=offers())
        binding = context.models.bind(BindingRequest(MODEL))
        self.assertIs(binding.tasks, context.tasks)
        kpi = resolve_kpi(binding)
        self.assertEqual(
            [o["task"] for o in kpi["objectives"]], ["embedding.retrieval.v1"]
        )
        registry = ComponentRegistry()
        register_model(registry, BindingRequest(MODEL), models=context.models)
        [component] = [
            component
            for component in registry.list()
            if component["output_schema"].get("properties", {}).get("metrics")
        ]
        self.assertIn(
            "recall_at_1",
            component["output_schema"]["properties"]["metrics"]["properties"],
        )

    def _pytorch_alone(self):
        """A site whose one image describes the pytorch document's methods. Every gear's
        declarations join (the host installs them for the defaults' workflow check) while the
        methods stay pytorch's: no ``mining.*`` contract is described."""
        pytorch = json.loads((DESCRIBE / "pytorch.json").read_text())
        for key in ("data_services", "deploy", "automl"):
            pytorch["capabilities"].setdefault("gears", {}).update(
                json.loads((DESCRIBE / f"{key}.json").read_text())["capabilities"]["gears"]
            )
        return Offers.from_documents({"pytorch": pytorch}, ImageRouting("pytorch", ("pytorch",), {}))

    def test_a_method_no_contract_declares_keeps_the_builtin_check(self):
        # ``quantize`` is a module the pytorch document declares methods of; none is called
        # ``site_method``, so the built-in ``load_cv_defaults`` check alone judges the override
        site = self._site({"quantize": {"site_method": {"anything": 10}}})
        context = load_site(site, offers=self._pytorch_alone())
        self.assertEqual(context.defaults["methods"]["quantize"]["site_method"], {"anything": 10})

    def test_a_module_no_described_image_declares_is_refused_naming_it(self):
        """A module is a name the documents declare: tao-khai lists none, so an override is
        checked against the modules of the site's described images."""
        offers = self._pytorch_alone()
        self.assertEqual(sorted(offers.modules()), ["distill", "measure", "nas", "quantize"])
        for module, entry in (
            ("mining", {"knn_embedding": {"top_k": 10}}),  # another image's module, not configured
            ("site_module", {"default": "site_method"}),  # a module no gear has
        ):
            with self.subTest(module), self.assertRaises(ValidationError) as caught:
                load_site(self._site({module: entry}), offers=offers)
            self.assertEqual(caught.exception.code, "invalid_config")
            self.assertIn(f"cv_defaults methods.{module}: no described image", caught.exception.message)
            self.assertIn("['distill', 'measure', 'nas', 'quantize']", caught.exception.message)
            self.assertEqual(list(caught.exception.detail["path"]), ["cv_defaults", "methods", module])

    def test_a_module_is_not_judged_while_an_image_lacks_its_document(self):
        """The site's modules are not all known yet: the override loads, as the gear overrides do."""
        pytorch = json.loads((DESCRIBE / "pytorch.json").read_text())
        partial = Offers.from_documents(
            {"pytorch": pytorch}, ImageRouting("pytorch", ("pytorch", "data_services"), {})
        )
        self.assertEqual(partial.undescribed, ("data_services",))
        context = load_site(self._site({"mining": {"knn_embedding": {"top_k": 10}}}), offers=partial)
        self.assertEqual(context.defaults["methods"]["mining"]["knn_embedding"]["top_k"], 10)


class StepCatalogRowsTests(unittest.TestCase):
    def test_the_catalog_lists_the_offered_step_types(self):
        """One ``steps`` row per declared step type a configured image offers — and every one
        spending no operation — with id, gear, summary, options, dataset roles, needs and
        gives."""
        rows = entries(context(offers()))
        by_id = {row["id"]: row for row in rows if row["kind"] == "steps"}
        for step_id in ("export", "mine", "compile"):
            self.assertIn(step_id, by_id)
        export = by_id["export"]
        self.assertEqual((export["gear"], export["operation"]), (None, "export"))
        self.assertEqual(
            (export["needs"], export["gives"]),
            (
                [{"slot": "checkpoint", "kind": "khai/checkpoint@1"},
                 {"slot": "student", "kind": "khai/student@1"}],
                [{"slot": "exported", "kind": "khai/model-export@1"}],
            ),
        )
        mine = by_id["mine"]
        self.assertEqual((mine["gear"], mine["operation"]), ("data_gear", None))
        self.assertEqual(
            mine["needs"],
            [{"slot": "report", "kind": "tao-data/report@1"},
             {"slot": "routing", "kind": "tao-data/routing@1"}],
        )
        self.assertEqual(
            mine["gives"],
            [{"slot": "selection", "kind": "khai/selection@1"},
             {"slot": "accumulated_selection", "kind": "tao-data/accumulated-selection@1"},
             {"slot": "mining_scores", "kind": "tao-data/mining-scores@1"}],
        )
        self.assertEqual(sorted(mine["options"]), ["heldout", "pool", "query"])
        self.assertEqual(mine["dataset_roles"], ["pool", "query", "heldout"])
        self.assertIn("required", mine)
        self.assertIn("summary", mine)
        compile_ = by_id["compile"]
        self.assertEqual((compile_["gear"], compile_["required"]), ("model_gear", ["deployment"]))
        self.assertEqual(compile_["gives"], [{"slot": "engine", "kind": "tao-deploy/engine@1"}])

    def test_a_step_type_no_configured_image_offers_has_no_row(self):
        """Only the data image is described: ``export``'s operation no image offers, ``mine``
        spends none."""
        data = json.loads((DESCRIBE / "data_services.json").read_text())
        site_offers = Offers.from_documents(
            {"data_services": data}, ImageRouting("data_services", ("data_services",), {})
        )
        rows = entries(context(site_offers, bindings=[]))
        step_ids = {row["id"] for row in rows if row["kind"] == "steps"}
        self.assertNotIn("export", step_ids)
        self.assertNotIn("compile", step_ids)
        self.assertIn("mine", step_ids)

    def test_a_task_profile_keeps_the_steps_its_bindings_run(self):
        """``steps`` rows whose operation a binding of the profile runs, plus the steps spending
        no operation; ``compile`` is no binding's operation."""
        steps = CvModelCatalog(context(offers())).steps("embedding.retrieval.v1")
        kept = {row["id"] for row in steps}
        self.assertIn("export", kept)
        self.assertIn("mine", kept)
        self.assertNotIn("compile", kept)
        without = {row["id"] for row in CvModelCatalog(context(offers())).steps()}
        self.assertIn("compile", without)


if __name__ == "__main__":
    unittest.main()
