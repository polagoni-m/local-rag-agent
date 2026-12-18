import math

import pytest

from ragagent.tools import (
    DistroTable,
    ToolError,
    build_registry,
    calculator,
    canonical_unit,
    convert_units,
    extract_distro_rows,
    safe_eval,
)

ROWS = [
    {"distro": "Jazzy Jalisco", "release_date": "May 23, 2024", "eol_date": "May 2029", "ros_boss": "A", "status": "released"},
    {"distro": "Iron Irwini", "release_date": "May 23, 2023", "eol_date": "December 4, 2024", "ros_boss": "B", "status": "released"},
]


@pytest.fixture
def reg():
    return build_registry(lambda q, k: [{"id": "d#0", "title": "t", "text": q}][:k], DistroTable(ROWS))


def test_schemas_are_valid_function_specs(reg):
    names = [s["function"]["name"] for s in reg.schemas()]
    assert names == ["search_docs", "calculator", "convert_units", "ros2_distro_info"]
    for s in reg.schemas():
        assert s["type"] == "function"
        assert s["function"]["parameters"]["type"] == "object"
        assert s["function"]["parameters"]["additionalProperties"] is False


@pytest.mark.parametrize("name,args,err", [
    ("nope", {}, "unknown tool"),
    ("calculator", "1+1", "JSON object"),
    ("calculator", {}, "'expression' is a required property"),
    ("calculator", {"expression": "1", "x": 2}, "Additional properties"),
    ("convert_units", {"value": "3", "from_unit": "m", "to_unit": "km"}, "is not of type 'number'"),
    ("search_docs", {"query": "qos", "k": 50}, "maximum"),
    ("ros2_distro_info", {"distro": "jazzy", "field": "codename"}, "is not one of"),
])
def test_schema_validation_errors(reg, name, args, err):
    msg = reg.validate(name, args)
    assert msg is not None and err in msg
    res = reg.call(name, args)
    assert not res.ok and err in res.error


def test_calls_succeed(reg):
    assert reg.call("search_docs", {"query": "qos", "k": 1}).content == [{"id": "d#0", "title": "t", "text": "qos"}]
    assert reg.call("calculator", {"expression": "3*60/0.02"}).content["value"] == 9000
    assert reg.call("ros2_distro_info", {"distro": "ROS 2 Iron", "field": "eol_date"}).content == {
        "distro": "Iron Irwini", "eol_date": "December 4, 2024"}
    # underscores / hyphens / "ROS 2" prefixes are normalised (test-run failure k18 passed "kilted_kaiju")
    for name in ["iron_irwini", "Iron-Irwini", "ros2 iron", "IRON"]:
        assert reg.call("ros2_distro_info", {"distro": name, "field": "ros_boss"}).content["distro"] == "Iron Irwini"
    bad = reg.call("ros2_distro_info", {"distro": "orbital"})
    assert not bad.ok and "unknown distribution" in bad.error
    assert len(reg.call("ros2_distro_info", {"distro": "all"}).content["distributions"]) == 2


def test_calculator_features_and_safety():
    assert safe_eval("2^10 + 24") == 1048
    assert math.isclose(safe_eval("sqrt(2)*100"), 141.42135623730951)
    assert safe_eval("days_between('2022-05-23', '2024-05-23')") == 731
    assert math.isclose(safe_eval("-pi/2"), -math.pi / 2)
    assert calculator("0.1+0.2")["value"] == 0.3
    for bad in ["__import__('os')", "().__class__", "open('x')", "a+1", "9**999", "1/0", "'abc'", "lambda: 1",
                "x" * 300]:
        with pytest.raises(ToolError):
            safe_eval(bad)


@pytest.mark.parametrize("v,f,t,expected", [
    (2.5, "m/s", "km/h", 9.0), (600, "rpm", "Hz", 10.0), (90, "degrees", "rad", math.pi / 2),
    (0.05, "s", "ms", 50.0), (1, "GiB", "MB", 1073.741824), (45, "deg/s", "rad/s", math.pi / 4),
    (3, "miles", "km", 4.828032), (5, "feet", "cm", 152.4), (10, "kph", "mps", 2.7777777778),
])
def test_convert_units(v, f, t, expected):
    assert convert_units(v, f, t)["result"] == pytest.approx(expected, rel=1e-9)


def test_convert_units_errors():
    with pytest.raises(ToolError, match="cannot convert"):
        convert_units(1, "m", "s")
    with pytest.raises(ToolError, match="unknown unit"):
        convert_units(1, "furlong", "m")
    assert canonical_unit("Hz") == canonical_unit("hz") == ("frequency", "Hz")


def test_extract_distro_rows():
    text = ("Distro | Release date | Logo | EOL date | ROS Boss\n"
            "Jazzy Jalisco | May 23, 2024 | | May 2029 | Someone\n"
            "beta3 | September 13, 2017 | | December 2017 | \n")
    future = "Distro | Release date | Logo | EOL date | ROS Boss\nMakoa Mata-mata | May 2027 | TBD | Dec 2028 | X"
    rows = extract_distro_rows(["no table here", text, future])
    assert [r["distro"] for r in rows] == ["Jazzy Jalisco", "Makoa Mata-mata"]
    assert rows[0]["eol_date"] == "May 2029" and rows[0]["status"] == "released"
    assert rows[1]["status"] == "planned"
