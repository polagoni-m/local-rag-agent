from ragagent.corpus import BASE_URL, Doc, load_docs, parse_html, select_urls, write_docs

HTML = """<html><body><nav>menu</nav>
<div itemprop="articleBody">
<div class="admonition"><p>You're reading the documentation for an older, but still supported, version of ROS 2.
 For information on the latest version, please have a look at Lyrical .</p></div>
<section><h1>Topics<a class="headerlink" href="#">¶</a></h1>
<p>Topics are one of the three primary styles.</p>
<!-- a CSS comment that must not leak -->
<section><h2>Usage</h2>
<p>Run this:</p>
<pre>$ ros2 topic list
/rosout</pre>
<ul><li>first item</li><li><p>para item</p></li></ul>
<table><tr><th>Distro</th><th>EOL</th></tr><tr><td>Jazzy</td><td>May 2029</td></tr></table>
</section></section></div><footer>foot</footer></body></html>"""


def test_parse_html_sections_code_tables():
    doc = parse_html(HTML, BASE_URL + "Concepts/Basic/About-Topics.html")
    assert doc.doc_id == "Concepts/Basic/About-Topics"
    assert doc.title == "Topics"
    heads = [s.heading for s in doc.sections]
    assert heads == ["Topics", "Usage"]
    usage = doc.sections[1].text
    assert "$ ros2 topic list\n/rosout" in usage
    assert "- first item" in usage and "para item" in usage
    assert "Distro | EOL" in usage and "Jazzy | May 2029" in usage
    full = " ".join(s.text for s in doc.sections)
    assert "older, but still supported" not in full
    assert "CSS comment" not in full and "menu" not in full and "foot" not in full
    assert "¶" not in doc.title


def test_select_urls_include_exclude():
    sitemap = "".join(f"<url><loc>{BASE_URL}{p}</loc></url>" for p in
                      ["Concepts/A.html", "Releases/X-Complete-Changelog.html", "Releases/Y.html", "Other.html",
                       "Concepts/A.html"])
    got = select_urls(sitemap, ["^Concepts", "^Releases"], ["Complete-Changelog"])
    assert got == [BASE_URL + "Concepts/A.html", BASE_URL + "Releases/Y.html"]


def test_docs_roundtrip(tmp_path):
    doc = parse_html(HTML, BASE_URL + "T.html")
    p = tmp_path / "d.jsonl.gz"
    write_docs([doc], p)
    first = p.read_bytes()
    write_docs([doc], p)
    assert p.read_bytes() == first  # deterministic gzip
    assert load_docs(p) == [doc]
    assert isinstance(load_docs(p)[0], Doc)
