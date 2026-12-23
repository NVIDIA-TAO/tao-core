# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``core.cv.components_gen``: ``render`` writes a gear's ``components.yaml`` — the header, then
the components with every object schema that occurs at least twice hoisted into ``$defs`` under
its ``names`` name (``compact``) and no YAML anchors; ``schemas_document`` publishes each model
under its public ``khai.cv.<name>`` id; ``job_entry``/``decided_entry`` carry the entry shapes.
"""

import tempfile
import unittest
from pathlib import Path

import pydantic
import yaml

from khai.core.cv import components_gen

HEADER = "# GENERATED. Do not edit.\n"
REPEATED = {"type": "object", "properties": {"x": {"type": "integer"}}}
NAMES = {"Repeated": REPEATED}


def _components():
    return {
        "a.job": components_gen.job_entry(
            "train",
            {"type": "object", "properties": {"data": REPEATED}},
            {"type": "object"},
            ("nas",),
            ("scoring",),
            "Train a round.",
        ),
        "a.decision": components_gen.decided_entry(
            "Decide.", {"type": "object"}, {"type": "object", "properties": {"other": REPEATED}}
        ),
    }


class ComponentsGenTests(unittest.TestCase):
    def test_render_writes_the_header_then_the_compacted_components(self):
        text = components_gen.render(HEADER, _components(), NAMES)
        self.assertTrue(text.startswith(HEADER))
        written = yaml.safe_load(text[len(HEADER):])
        self.assertEqual(written["a.job"]["uses"], {"methods": ["nas"], "values": ["scoring"]})
        self.assertIsNone(written["a.decision"]["operation"])
        defs = written["$defs"]
        self.assertEqual(list(defs), ["Repeated"])
        self.assertEqual(defs["Repeated"], REPEATED)
        self.assertEqual(written["a.job"]["request"]["properties"]["data"], {"$ref": "#/$defs/Repeated"})

    def test_render_repeats_a_schema_in_full_when_it_occurs_once(self):
        components = {"one": components_gen.decided_entry("S.", REPEATED, {"type": "object"})}
        written = yaml.safe_load(components_gen.render(HEADER, components, NAMES)[len(HEADER):])
        self.assertNotIn("$defs", written)
        self.assertEqual(written["one"]["request"], REPEATED)

    def test_schemas_document_publishes_each_model_under_its_public_id(self):
        class Model(pydantic.BaseModel):
            id: str

        text = components_gen.schemas_document({"thing.v1": Model})
        self.assertTrue(text.startswith(components_gen.SCHEMAS_HEADER))
        written = yaml.safe_load(text[len(components_gen.SCHEMAS_HEADER):])
        self.assertEqual(written["thing.v1"]["$id"], "khai.cv.thing.v1")
        self.assertEqual(
            written["thing.v1"],
            {"$id": "khai.cv.thing.v1", "properties": {"id": {"type": "string"}},
             "required": ["id"], "type": "object"},
        )

    def test_main_writes_and_checks_the_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "components.yaml"
            documents = {target: "the text\n"}
            self.assertEqual(components_gen.main(documents, ["--check"]), 1)
            self.assertEqual(components_gen.main(documents, []), 0)
            self.assertEqual(target.read_text(), "the text\n")
            self.assertEqual(components_gen.main(documents, ["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
