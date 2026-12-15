# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: html_text on documentation-shaped HTML."""

import time

import pytest

from khai.core.errors import CapabilityError
from khai.integrations.knowledge.sources import SourceInput, html_text, parse_source


def lines(html):
    return [line for line in html_text(html).split("\n") if line]


def test_nested_lists_keep_every_item():
    out = lines("<ul><li>Outer<ul><li>Inner one</li><li>Inner two</li></ul></li><li>Last</li></ul>")
    assert "- Outer" in out and "- Inner one" in out and "- Inner two" in out and "- Last" in out


def test_text_after_a_nested_list_stays_in_the_outer_item():
    out = lines("<ul><li>Outer<ul><li>Inner</li></ul>tail text</li></ul>")
    assert any("tail text" in line for line in out)


def test_tables_with_th_and_td():
    out = lines(
        "<table><thead><tr><th>Action</th><th>Key</th></tr></thead>"
        "<tbody><tr><td>train</td><td>dataset.train</td></tr><tr><td>eval</td><td></td></tr></tbody></table>"
    )
    assert out == ["Action | Key", "train | dataset.train", "eval"]


def test_a_paragraph_inside_a_cell_stays_in_its_row():
    out = lines("<table><tr><td><p>train</p></td><td><p>dataset.train</p></td></tr></table>")
    assert out == ["train | dataset.train"], out


def test_a_br_inside_a_cell_stays_in_its_row():
    out = lines("<table><tr><td>a<br>b</td><td>c</td></tr></table>")
    assert len(out) == 1 and "c" in out[0], out


def test_unclosed_cells_keep_their_text():
    """HTML allows omitting </td>; the text of every cell must survive."""
    out = lines("<table><tr><td>alpha<td>beta</tr></table>")
    assert out == ["alpha | beta"], out


def test_entities_and_char_refs_are_decoded():
    out = lines("<p>R&amp;D &lt;tag&gt; &#169; &copy; &nbsp;x</p>")
    assert out == ["R&D <tag> © © x"]


def test_br_breaks_lines():
    out = lines("<p>one<br>two<br/>three</p>")
    assert out == ["one", "two", "three"]


def test_script_style_and_nav_inside_body_are_dropped():
    out = html_text(
        "<body><nav>Menu</nav><p>Keep</p><script>var leak = 1;</script><style>.x{}</style>"
        "<noscript>nojs</noscript><p>Also</p></body>"
    )
    assert "leak" not in out and "Menu" not in out and ".x" not in out and "nojs" not in out
    assert "Keep" in out and "Also" in out


def test_an_unclosed_head_does_not_swallow_the_body():
    """</head> is optional in HTML; a page without it must still yield its body text."""
    out = html_text("<html><head><title>T</title><body><h1>Title</h1><p>Body text.</p></body></html>")
    assert "Body text." in out, out


def test_a_page_title_inside_header_is_kept():
    """Doc sites (Sphinx, MkDocs) often put the page's h1 inside <header>."""
    out = html_text("<body><header><h1>RT-DETR</h1></header><p>Real-time detector.</p></body>")
    assert "# RT-DETR" in out, out


def test_malformed_html_does_not_raise():
    out = html_text("<div><p>Unclosed <b>bold <i>italic</div></span></p><<>>&bogus; <p>Fine")
    assert "Unclosed" in out and "Fine" in out


def test_a_huge_page_is_parsed_quickly_and_bounded_by_parse_source():
    row = "<tr><td>cell</td><td>value</td></tr>"
    page = "<html><body><table>" + row * 200_000 + "</table></body></html>"
    started = time.monotonic()
    text = html_text(page)
    assert time.monotonic() - started < 30
    assert text.count("cell | value") == 200_000
    source = SourceInput(source_id="h", source_version="1", name="page.html", data=page.encode())
    with pytest.raises(CapabilityError):  # 2.8 M characters of text > MAX_EXTRACTED_CHARS
        parse_source(source)


def test_headings_keep_their_level():
    out = lines("<h1>A</h1><h3>B <code>x</code></h3><p>t</p>")
    assert out == ["# A", "### B x", "t"]
