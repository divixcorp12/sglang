"""The DFLY arm is production's recipe with only the drafter swapped, and building it leaves production alone."""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import arm  # noqa: E402
import arm_env  # noqa: E402

PER_ARM_FLAGS = ("--host", "--port", "--speculative-algorithm", "--speculative-draft-model-path")
DSPARK_ONLY_ENV = (
    "SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS",
    "SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH",
)
HOT_CACHE_ENV = "SGLANG_EXPERT_STREAM_HOT_GPU_MB"
VICTIM_LANES_ENV = "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES"
CONFIDENCE_CUT_ENV = "SGLANG_DSPARK_CONFIDENCE_CUT"
DRAFT_ROUTES_ENV = "SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH"
DRAFT_INPUTS_ENV = "SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR"
CAPTURE_DIR_ENV = "SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR"
PROBE_VERIFIES_ENV = "SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_PROBE_VERIFIES"


def _without(argv, flags):
    kept, skip = [], False
    for word in argv:
        if skip:
            skip = False
        elif word in flags or word.startswith("--speculative-dspark-"):
            skip = True
        else:
            kept.append(word)
    return kept


def _value(argv, flag):
    assert argv.count(flag) == 1, flag
    return argv[argv.index(flag) + 1]


def test_the_dfly_arm_launches_dfly_with_the_released_drafter_and_the_production_pin():
    argv = list(arm.dfly_recipe().argv)
    assert _value(argv, "--speculative-algorithm") == "DFLY"
    assert _value(argv, "--speculative-draft-model-path") == "/mnt/nvme0/dsv41-1214/dfly2-b6"
    assert _value(argv, "--max-total-tokens") == "409600"
    assert not [word for word in argv if word.startswith("--speculative-dspark-")]
    assert _value(argv, "--port") != str(arm_env.PROD_PORT)
    assert _value(argv, "--host") == "127.0.0.1"


def test_the_dfly_arm_keeps_every_non_speculative_production_flag():
    production = arm_env.ServerArgs.prod().argv()
    assert _without(arm.dfly_recipe().argv, PER_ARM_FLAGS) == _without(production, PER_ARM_FLAGS)


def test_the_dfly_env_drops_only_dspark_draft_settings_and_sets_its_own_hot_cache():
    env = arm.dfly_recipe(hot_gpu_mb="5000").env
    expected = {
        key: value
        for key, value in arm_env.prod_env().items()
        if not key.startswith("SGLANG_DSPARK_") and key not in DSPARK_ONLY_ENV
    }
    assert env == {**expected, HOT_CACHE_ENV: "5000"}


def test_the_dfly_arm_keeps_production_victim_lanes_unless_told_fewer():
    production = arm_env.prod_env()[VICTIM_LANES_ENV]
    assert arm.dfly_recipe().env[VICTIM_LANES_ENV] == production
    assert arm.dfly_recipe(victim_lanes="4").env[VICTIM_LANES_ENV] == "4"


def test_the_dfly_arm_records_draft_routes_only_when_given_a_path():
    assert DRAFT_ROUTES_ENV not in arm.dfly_recipe().env
    assert arm.dfly_recipe(draft_routes_path="/tmp/routes.jsonl").env[DRAFT_ROUTES_ENV] == "/tmp/routes.jsonl"


def test_the_dfly_arm_takes_exl3_experts_only_when_given_a_directory():
    released, converted = arm.dfly_recipe(), arm.dfly_recipe(expert_path="/converted")
    assert "--speculative-dfly-expert-path" not in released.argv
    assert _value(list(converted.argv), "--speculative-dfly-expert-path") == "/converted"
    assert _without(converted.argv, ("--speculative-dfly-expert-path",)) == list(released.argv)
    assert converted.env == released.env


def test_a_resident_set_puts_the_other_draft_experts_on_the_cpu_as_production_does():
    all_gpu = arm.dfly_recipe(expert_path="/converted", hot_gpu_mb="5000")
    tiered = arm.dfly_recipe(expert_path="/converted", hot_gpu_mb="5000", draft_resident_path="/resident.json")
    enable, resident = DSPARK_ONLY_ENV
    assert tiered.env == {**all_gpu.env, enable: arm_env.prod_env()[enable], resident: "/resident.json"}
    assert tiered.argv == all_gpu.argv


def test_the_tiered_arm_starts_at_productions_hot_cache_and_victim_lanes_unless_told_otherwise():
    production = arm_env.prod_env()
    tiered = dict(expert_path="/converted", draft_resident_path="/resident.json")
    env = arm.dfly_recipe(**tiered).env
    assert (env[HOT_CACHE_ENV], env[VICTIM_LANES_ENV]) == (production[HOT_CACHE_ENV], "8")
    env = arm.dfly_recipe(**tiered, hot_gpu_mb="5000", victim_lanes="4").env
    assert (env[HOT_CACHE_ENV], env[VICTIM_LANES_ENV]) == ("5000", "4")



def test_a_resident_set_without_exl3_experts_is_refused():
    with pytest.raises(ValueError, match="expert_path"):
        arm.dfly_recipe(draft_resident_path="/resident.json")


def test_the_dfly_arm_records_draft_inputs_only_when_given_a_directory():
    assert DRAFT_INPUTS_ENV not in arm.dfly_recipe().env
    assert arm.dfly_recipe(draft_inputs_dir="/tmp/inputs").env[DRAFT_INPUTS_ENV] == "/tmp/inputs"



def test_the_dspark_arm_is_the_production_recipe_on_a_private_port():
    recipe = arm.dspark_recipe()
    production = arm_env.ServerArgs.prod().argv()
    assert recipe.env == arm_env.prod_env()
    assert _without_address(recipe.argv) == _without_address(production)
    assert _value(list(recipe.argv), "--port") != str(arm_env.PROD_PORT)


def test_the_dspark_arm_changes_only_the_block_size_when_told():
    production = arm.dspark_recipe()
    recipe = arm.dspark_recipe(block_size=8)
    assert _value(list(production.argv), "--speculative-dspark-block-size") == "5"
    assert _value(list(recipe.argv), "--speculative-dspark-block-size") == "8"
    assert recipe.env == production.env
    assert _without(recipe.argv, ()) == _without(production.argv, ())


def test_a_gpu_draft_swaps_the_draft_and_drops_the_draft_cpu_experts():
    production = arm.dspark_recipe()
    recipe = arm.dspark_recipe(gpu_draft_path="/drafts/official")
    assert _value(list(recipe.argv), "--speculative-draft-model-path") == "/drafts/official"
    assert _without(recipe.argv, PER_ARM_FLAGS) == _without(production.argv, PER_ARM_FLAGS)
    kept = {key: value for key, value in production.env.items() if key not in DSPARK_ONLY_ENV}
    assert recipe.env == kept | {HOT_CACHE_ENV: arm.HOT_GPU_MB}


def test_the_dspark_arm_takes_a_hot_cache_size_and_victim_lanes():
    production = arm.dspark_recipe()
    recipe = arm.dspark_recipe(gpu_draft_path="/drafts/official", hot_gpu_mb="7168", victim_lanes="4")
    assert production.env[VICTIM_LANES_ENV] != "4"
    assert recipe.env[HOT_CACHE_ENV] == "7168"
    assert recipe.env[VICTIM_LANES_ENV] == "4"


def test_the_dspark_arm_without_the_confidence_cut_drops_every_cut_setting():
    production = arm.dspark_recipe()
    recipe = arm.dspark_recipe(confidence_cut=False)
    assert production.env[CONFIDENCE_CUT_ENV] == "1"
    kept = {key: value for key, value in production.env.items() if not key.startswith(CONFIDENCE_CUT_ENV)}
    assert recipe.env == kept
    assert recipe.argv == production.argv


def test_the_dspark_arm_with_a_capture_directory_adds_only_that_setting():
    plain = arm.dspark_recipe()
    recipe = arm.dspark_recipe(capture_dir="/captures/a")
    assert recipe.env == {**arm_env.prod_env(), CAPTURE_DIR_ENV: "/captures/a"}
    assert recipe.argv == plain.argv


def test_the_capture_option_reaches_the_served_dspark_recipe(monkeypatch, tmp_path):
    served = []
    monkeypatch.setattr(arm, "serve", lambda *, recipe, run_dir: served.append(recipe) or 0)
    monkeypatch.setattr(sys, "argv", ["arm.py", "DSPARK", "--capture-dir", "/captures/a", "--run-dir", str(tmp_path)])
    assert arm.main() == 0
    assert served == [arm.dspark_recipe(capture_dir="/captures/a")]


def test_the_dfly_arm_refuses_a_capture_directory_before_serving(monkeypatch, tmp_path):
    served = []
    monkeypatch.setattr(arm, "serve", lambda *, recipe, run_dir: served.append(recipe) or 0)
    monkeypatch.setattr(sys, "argv", ["arm.py", "DFLY", "--capture-dir", "/captures/a", "--run-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        arm.main()
    assert exit_info.value.code == 2
    assert not served


def test_the_dspark_arm_with_a_probe_count_adds_one_setting_to_the_capture_recipe():
    capture = arm.dspark_recipe(capture_dir="/captures/a")
    recipe = arm.dspark_recipe(capture_dir="/captures/a", capture_probe_verifies=3)
    assert recipe.env == {**capture.env, PROBE_VERIFIES_ENV: "3"}
    assert recipe.argv == capture.argv
    assert PROBE_VERIFIES_ENV not in capture.env
    assert PROBE_VERIFIES_ENV not in arm.dspark_recipe().env


def test_a_probe_count_without_a_capture_directory_builds_no_recipe():
    with pytest.raises(ValueError, match="capture_dir"):
        arm.dspark_recipe(capture_probe_verifies=3)


def test_the_probe_option_reaches_the_served_dspark_recipe(monkeypatch, tmp_path):
    served = []
    monkeypatch.setattr(arm, "serve", lambda *, recipe, run_dir: served.append(recipe) or 0)
    argv = ["arm.py", "DSPARK", "--capture-dir", "/captures/a", "--capture-probe-verifies", "3"]
    monkeypatch.setattr(sys, "argv", [*argv, "--run-dir", str(tmp_path)])
    assert arm.main() == 0
    assert served == [arm.dspark_recipe(capture_dir="/captures/a", capture_probe_verifies=3)]


@pytest.mark.parametrize(
    "options",
    (
        ["DSPARK", "--capture-probe-verifies", "3"],
        ["DFLY", "--capture-probe-verifies", "3"],
        ["DFLY", "--capture-dir", "/captures/a", "--capture-probe-verifies", "3"],
        ["DSPARK", "--capture-dir", "/captures/a", "--capture-probe-verifies", "0"],
        ["DSPARK", "--capture-dir", "/captures/a", "--capture-probe-verifies", "-1"],
    ),
)
def test_an_unusable_probe_option_is_an_argument_error_before_serving(monkeypatch, tmp_path, options):
    served = []
    monkeypatch.setattr(arm, "serve", lambda *, recipe, run_dir: served.append(recipe) or 0)
    monkeypatch.setattr(sys, "argv", ["arm.py", *options, "--run-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exit_info:
        arm.main()
    assert exit_info.value.code == 2
    assert not served


def _without_address(argv):
    kept, skip = [], False
    for word in argv:
        if skip:
            skip = False
        elif word in ("--host", "--port"):
            skip = True
        else:
            kept.append(word)
    return kept


def test_building_the_arms_leaves_production_unchanged():
    env, argv = arm_env.prod_env(), arm_env.ServerArgs.prod().argv()
    arm.dfly_recipe()
    arm.dspark_recipe()
    assert arm_env.prod_env() == env
    assert arm_env.ServerArgs.prod().argv() == argv


def test_an_arm_refuses_the_production_port():
    with pytest.raises(ValueError, match="production"):
        arm.dfly_recipe(port=arm_env.PROD_PORT)
    with pytest.raises(ValueError, match="production"):
        arm.dspark_recipe(port=arm_env.PROD_PORT)
