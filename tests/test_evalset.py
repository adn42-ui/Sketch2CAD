"""The frozen synthetic final-test set stays frozen, and the benchmarks guard its seeds."""

import json

import pytest

from sketch2cad import evalset


def test_reserved_seeds_are_refused_without_flag():
    with pytest.raises(SystemExit):
        evalset.check_seed(900_000, final_test=False)
    with pytest.raises(SystemExit):
        evalset.check_seed(950_123, final_test=False)
    evalset.check_seed(7100, final_test=False)  # development seeds are fine


def test_final_test_flag_needs_a_frozen_block():
    with pytest.raises(SystemExit):
        evalset.check_seed(7100, final_test=True)
    for b in evalset.BLOCKS:
        evalset.check_seed(b.seed, final_test=True)


def test_blocks_are_in_the_reserved_range_and_disjoint():
    seeds = [b.seed for b in evalset.BLOCKS]
    assert all(s >= evalset.RESERVED_MIN for s in seeds)
    assert len(set(seeds)) == len(seeds)


def test_manifest_matches_block_definitions():
    m = evalset.load_manifest("test_v1")
    assert [(b["name"], b["seed"], b["n"], b["config"], b["render"]) for b in m["blocks"]] == [
        (b.name, b.seed, b.n, b.config, b.render) for b in evalset.BLOCKS]
    for b in m["blocks"]:
        assert [s["i"] for s in b["samples"]] == list(range(b["n"]))


def test_code_still_reproduces_one_sample_per_block():
    """If this fails, a code change altered the frozen test data: re-freeze under a new version and
    log it, never edit the manifest."""
    m = evalset.load_manifest("test_v1")
    for bd in m["blocks"]:
        b = evalset.Block(**{k: bd[k] for k in evalset.Block.__dataclass_fields__})
        s = bd["samples"][7]
        pattern, photo = evalset.generate(b, s["i"])
        assert evalset._sha(evalset.pattern_bytes(pattern)) == s["pattern_sha256"], b.name
        assert evalset.photo_hash(photo) == s["photo_sha256"], b.name
        stored = json.loads((evalset.ROOT / "test_v1" / "patterns" / f"{b.name}_{s['i']:03d}.json").read_text())
        assert stored == json.loads(evalset.pattern_bytes(pattern))
