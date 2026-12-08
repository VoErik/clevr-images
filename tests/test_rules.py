import random

import pytest

from clevr_hans.rules import (
    AbstractWorld, All, ConcreteWorld, Count, Exists, Polarity, RuleError, Vocabulary, legacy_class_to_data,
    parse_formula, parse_pattern,
)

VOCAB = Vocabulary(
    shapes=("cube", "sphere", "cylinder"),
    sizes=("large", "small"),
    colors=("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"),
    materials=("rubber", "metal"),
)


def obj(shape="cube", size="large", color="red", material="rubber", rx=0.0, fy=0.0):
    region = ("front" if fy > 0 else "behind") + "-" + ("right" if rx > 0 else "left")
    return {"shape": shape, "size": size, "color": color, "material": material, "rx": rx, "fy": fy, "region": region}


def holds(rule, objects):
    return parse_formula(rule, VOCAB).evaluate(ConcreteWorld(objects))


def test_pattern_values():
    p = parse_pattern({"color": ["red", "blue"], "material": {"not": "metal"}, "shape": ""}, VOCAB, "p")
    assert p.matches(obj(color="blue"))
    assert not p.matches(obj(color="green"))
    assert not p.matches(obj(material="metal"))
    assert p.get("shape") is None


def test_region_names():
    p = parse_pattern({"region": "front left"}, VOCAB, "p")
    assert p.get("region") == {"front-left"}
    assert parse_pattern({"general_position": "top"}, VOCAB, "p").get("region") == {"behind-left", "behind-right"}


@pytest.mark.parametrize("bad, message", [
    ({"color": "redd"}, "unknown color"),
    ({"colour": "red"}, "unknown attribute"),
    ({"region": "up"}, "unknown region"),
    ({"color": {"not": ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]}}, "nothing can match"),
])
def test_pattern_errors(bad, message):
    with pytest.raises(RuleError, match=message):
        parse_pattern(bad, VOCAB, "p")


def test_exists_distinct_objects_and_relations():
    rule = {"exists": {"c": {"color": "cyan"}, "r1": {"color": "red"}, "r2": {"color": "red"}},
            "where": [["c", "front", "r1"], ["c", "front", "r2"]]}
    cyan, red_back, red_back2 = obj(color="cyan", fy=1.0), obj(color="red", fy=0.0), obj(color="red", fy=-1.0)
    assert holds(rule, [cyan, red_back, red_back2])
    assert not holds(rule, [cyan, red_back])  # needs two distinct red objects
    assert not holds(rule, [cyan, red_back, obj(color="red", fy=2.0)])  # one red is in front of cyan
    # eps: 0.1 in front is not "in front"
    assert not holds(rule, [cyan, obj(color="red", fy=0.95), red_back2])


def test_attribute_relations():
    rule = {"exists": {"a": {"material": "metal"}, "b": {"material": "metal"}}, "where": [["a", "same_color", "b"]]}
    assert holds(rule, [obj(material="metal", color="red"), obj(material="metal", color="red", shape="sphere")])
    assert not holds(rule, [obj(material="metal", color="red"), obj(material="metal", color="blue")])


def test_count_forall_none_not_if():
    scene = [obj(color="red", shape="cube"), obj(color="red", shape="cube", size="small"), obj(color="blue", shape="sphere")]
    assert holds({"count": {"color": "red"}, "exactly": 2}, scene)
    assert not holds({"count": {"color": "red"}, "max": 1}, scene)
    assert holds({"forall": {"color": "red"}, "then": {"shape": "cube"}}, scene)
    assert not holds({"forall": {"color": "red"}, "then": {"size": "large"}}, scene)
    assert holds({"none": {"color": "green"}}, scene)
    assert holds({"not": {"exists": [{"color": "green"}]}}, scene)
    assert holds({"if": {"exists": [{"color": "green"}]}, "then": {"none": {"color": "red"}}}, scene)  # vacuous
    assert not holds({"if": {"exists": [{"color": "blue"}]}, "then": {"none": {"color": "red"}}}, scene)
    assert holds({"if": {"exists": [{"color": "green"}]}, "then": {"none": {}}, "else": {"exists": [{"shape": "sphere"}]}},
                 scene)
    assert holds({"any": [{"exists": [{"color": "green"}]}, {"exists": [{"color": "blue"}]}]}, scene)
    assert holds([{"exists": [{"color": "blue"}]}, {"count": {}, "min": 3}], scene)


def test_polarity():
    p = lambda r: parse_formula(r, VOCAB).polarity  # noqa: E731
    assert p({"exists": [{}]}) is Polarity.MONOTONE
    assert p({"forall": {}, "then": {"color": "red"}}) is Polarity.ANTITONE
    assert p({"none": {"color": "red"}}) is Polarity.ANTITONE
    assert p({"not": {"exists": [{}]}}) is Polarity.ANTITONE
    assert p({"all": [{"exists": [{}]}, {"none": {}}]}) is Polarity.MIXED
    # exactly is split into a monotone minimum and an antitone maximum
    f = parse_formula({"count": {"color": "red"}, "exactly": 2}, VOCAB)
    assert isinstance(f, All) and [c.polarity for c in f.children] == [Polarity.MONOTONE, Polarity.ANTITONE]


def test_plan_and_weights():
    f = parse_formula({"any": [{"exists": [{"color": "red"}]}, {"exists": [{"color": "blue"}, {"color": "blue"}]}],
                       "weights": [0.9, 0.1]}, VOCAB)
    rng = random.Random(0)
    sizes = [len(f.plan(rng, VOCAB).patterns) for _ in range(5000)]
    assert 0.08 < sizes.count(2) / len(sizes) < 0.12


def test_plan_reuses_objects_across_conjunction():
    f = parse_formula({"all": [
        {"exists": {"a": {"material": "metal"}, "b": {"material": "metal"}}, "where": [["a", "same_color", "b"]]},
        {"count": {"material": "metal"}, "exactly": 2},
        {"exists": [{"material": "metal"}]},
    ]}, VOCAB)
    plan = f.plan(random.Random(0), VOCAB)
    assert len(plan.patterns) == 2


def test_abstract_world_implication():
    sub = parse_formula({"exists": [{"shape": "cylinder", "material": "metal", "region": "right"}] * 3}, VOCAB)
    big = parse_formula({"exists": [{"shape": "sphere", "region": "left"}] * 3
                         + [{"shape": "cylinder", "material": "metal", "region": "right"}] * 3}, VOCAB)
    small = parse_formula({"exists": [{"shape": "sphere", "region": "left"}] * 3}, VOCAB)
    rng = random.Random(0)
    assert sub.evaluate(big.plan(rng, VOCAB).abstract_world(VOCAB))
    assert not sub.evaluate(small.plan(rng, VOCAB).abstract_world(VOCAB))
    # unspecified attributes are not assumed: a "red" requirement is not implied by an object of any color
    w = AbstractWorld([parse_pattern({"shape": "cube"}, VOCAB, "p").domains(VOCAB)], [], VOCAB)
    assert not parse_formula({"exists": [{"color": "red"}]}, VOCAB).evaluate(w)
    assert parse_formula({"exists": [{"shape": ["cube", "sphere"]}]}, VOCAB).evaluate(w)
    # non-monotone formulas are never "proven"
    assert not parse_formula({"none": {"color": "red"}}, VOCAB).evaluate(w)


@pytest.mark.parametrize("bad, message", [
    ({"exists": [{}], "count": {}}, "exactly one of"),
    ({"exist": [{}]}, "exactly one of"),
    ({"exists": {"a": {}}, "where": [["a", "above", "a"]]}, "unknown relation"),
    ({"exists": {"a": {}}, "where": [["a", "left", "b"]]}, "not an object"),
    ({"count": {}, "min": 3, "max": 2}, "larger than max"),
    ({"forall": {}}, "needs a 'then'"),
    ({"any": [{"none": {}}], "weights": [1, 2]}, "weights"),
])
def test_formula_errors(bad, message):
    with pytest.raises(RuleError, match=message):
        parse_formula(bad, VOCAB)


def test_legacy_conversion():
    legacy = [{"color": "cyan", "relationships": {"behind": [1, 2]}},
              {"color": "red", "relationships": {"front": [0]}},
              {"color": "red", "relationships": {"front": [0]}}]
    data = legacy_class_to_data(legacy)
    assert data["where"] == [["o1", "behind", "o0"], ["o2", "behind", "o0"]]
    f = parse_formula(data, VOCAB)
    assert isinstance(f, Exists) and len(f.patterns) == 3
    variations = {"a": {"0.9": [{"shape": "sphere", "general_position": "left"}]},
                  "b": {"0.1": [{"shape": "cube", "material": "", "color": ""}]}}
    data = legacy_class_to_data(variations)
    assert data["weights"] == [0.9, 0.1]
    assert data["any"][0] == {"exists": {"o0": {"shape": "sphere", "region": "left"}}}
    assert data["any"][1] == {"exists": {"o0": {"shape": "cube"}}}


def test_to_data_roundtrip():
    rule = {"all": [
        {"exists": {"a": {"color": "red"}, "b": {"shape": ["cube", "sphere"]}}, "where": [["a", "left", "b"]]},
        {"forall": {"color": "red"}, "then": {"material": "metal"}},
        {"if": {"count": {"size": "small"}, "min": 2}, "then": {"not": {"exists": [{"color": "gray"}]}}},
        {"any": [{"none": {"color": "blue"}}, {"count": {}, "max": 4}], "weights": [1, 3]},
    ]}
    f = parse_formula(rule, VOCAB)
    g = parse_formula(f.to_data(), VOCAB)
    rng = random.Random(1)
    for _ in range(300):
        scene = [obj(shape=rng.choice(VOCAB.shapes), size=rng.choice(VOCAB.sizes), color=rng.choice(VOCAB.colors),
                     material=rng.choice(VOCAB.materials), rx=rng.uniform(-3, 3), fy=rng.uniform(-3, 3))
                 for _ in range(rng.randint(1, 8))]
        assert f.evaluate(ConcreteWorld(scene)) == g.evaluate(ConcreteWorld(scene))


def test_count_type():
    assert isinstance(parse_formula({"count": {}, "min": 2}, VOCAB), Count)
