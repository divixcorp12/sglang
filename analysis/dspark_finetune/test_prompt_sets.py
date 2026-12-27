import ast
import json
import random

import pytest
from capture_client import file_sha256, load_prompts
from prompt_sets import (
    GREEDY,
    MAX_CHAT_CHARS,
    MAX_PROMPT_CHARS,
    SAMPLED,
    PromptSetError,
    Quotas,
    build_sets,
    main,
    parse_chat_text,
    render_strandset,
)

SEED = 7
BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>Reasoning Effort: 75 (range 1-100)\n\n"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"

QUOTAS = Quotas(
    fit={"py-mc": 40, "rs-mc": 20, "rs-ss-code_generation": 12, "rs-ss-bug_detection": 8},
    dev={"py-mc": 4, "rs-mc": 2, "rs-ss-code_generation": 2, "chat": 3},
    heldout={"py-mc": 3, "rs-mc": 2, "rs-ss-code_generation": 2, "chat": 3},
)


def _magicoder(*, count, lang):
    return [{"lang": lang, "problem": f"Write a {lang} function number {i} that sorts a list."} for i in range(count)]


def _strandset(*, crates, per_crate, category):
    fields = {
        "code_generation": lambda tag: {
            "title": "A title",
            "description": f"Parse record {tag}.",
            "code_context": "use std::io;",
            "function_signature": f"fn parse_{tag}() -> io::Result<()>",
        },
        "bug_detection": lambda tag: {"buggy_code": f"let x_{tag} = 1 / 0;", "code_context": "fn main() {}"},
    }[category]
    return [
        {
            "crate_name": f"crate-{category}-{crate}",
            "task_category": category,
            "input_data": repr(fields(f"{crate}_{item}")),
        }
        for crate in range(crates)
        for item in range(per_crate)
    ]


def _chat(*, count):
    return [
        {"domain": "chat", "group": f"chat:{i}", "text": f"{BOS}{SYSTEM}{USER}question {i}{ASSISTANT}<think>"}
        for i in range(count)
    ]


def _inputs():
    return {
        "magicoder_rows": _magicoder(count=1500, lang="python")
        + _magicoder(count=900, lang="rust")
        + _magicoder(count=50, lang="cpp"),
        "strandset_rows": _strandset(crates=400, per_crate=3, category="code_generation")
        + _strandset(crates=400, per_crate=3, category="bug_detection"),
        "chat_rows": _chat(count=40),
        "seed_prompts": [
            {
                "id": "py-01-lru",
                "messages": [{"role": "user", "content": "Write an LRU cache."}],
                "sampling": {"temperature": 0.6, "top_p": 0.95},
                "max_tokens": 512,
            }
        ],
    }


def _build(**overrides):
    return build_sets(**{**_inputs(), "quotas": QUOTAS, "seed": SEED, **overrides})


def _text(prompt):
    return "\n".join(message["content"] for message in prompt["messages"])


def _stratum(prompt):
    split, _, rest = prompt["id"].partition("-")
    return split, rest.rsplit("-", 1)[0]


def test_a_code_generation_task_renders_its_description_signature_and_context():
    prompt = render_strandset(
        category="code_generation",
        fields={
            "title": "Filter connections",
            "description": "Accept only allowed peers.",
            "code_context": "use tokio::net::TcpListener;",
            "function_signature": "fn accepted(listener: TcpListener)",
        },
    )

    assert prompt.startswith("Accept only allowed peers.")
    assert "```rust\nfn accepted(listener: TcpListener)\n```" in prompt
    assert "```rust\nuse tokio::net::TcpListener;\n```" in prompt


def test_a_task_without_context_names_no_surrounding_code():
    prompt = render_strandset(category="bug_detection", fields={"buggy_code": "let x = 1 / 0;", "code_context": ""})

    assert "```rust\nlet x = 1 / 0;\n```" in prompt
    assert prompt.count("```rust") == 1


@pytest.mark.parametrize(
    "category, fields",
    [
        ("function_naming", {"code": "fn __placeholder__() {}", "code_context": ""}),
        ("code_generation", {"description": "No signature."}),
        ("code_refactoring", {"code_before": 3, "code_context": ""}),
    ],
)
def test_a_category_without_a_template_or_a_task_without_its_fields_gives_no_prompt(category, fields):
    assert render_strandset(category=category, fields=fields) is None


def test_a_chat_text_parses_back_into_its_turns():
    text = f"{BOS}{SYSTEM}{USER}first{ASSISTANT}</think>an answer{EOS}{USER}second {ASSISTANT}<think>"

    assert parse_chat_text(text=text) == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "an answer"},
        {"role": "user", "content": "second"},
    ]


@pytest.mark.parametrize(
    "text",
    [
        f"{BOS}{SYSTEM}no turns at all",
        f"{BOS}{USER}asked{ASSISTANT}</think>answered{EOS}",
        f"{BOS}{USER}{ASSISTANT}<think>",
    ],
)
def test_a_chat_text_that_does_not_end_on_a_user_turn_is_not_a_prompt(text):
    assert parse_chat_text(text=text) is None


def test_each_list_holds_its_quota_of_each_stratum():
    sets = _build()

    capture = [_stratum(prompt) for prompt in sets.capture]
    for split, quota in (("fit", QUOTAS.fit), ("dev", QUOTAS.dev)):
        for stratum, count in quota.items():
            assert capture.count((split, stratum)) == count, (split, stratum)
    assert len(sets.capture) == sum(QUOTAS.fit.values()) + sum(QUOTAS.dev.values())
    heldout = [_stratum(prompt) for prompt in sets.heldout_code[1:] + sets.heldout_chat]
    for stratum, count in QUOTAS.heldout.items():
        assert heldout.count(("heldout", stratum)) == count, stratum
    assert sets.counts["fit"] == QUOTAS.fit
    assert sets.counts["dev"] == QUOTAS.dev
    assert sets.counts["heldout"] == QUOTAS.heldout


def test_the_seed_prompts_open_the_held_out_code_list_unchanged():
    sets = _build()

    assert sets.heldout_code[0] == _inputs()["seed_prompts"][0]
    assert all(_stratum(prompt)[1] != "chat" for prompt in sets.heldout_code[1:])
    assert all(_stratum(prompt) == ("heldout", "chat") for prompt in sets.heldout_chat)


def test_the_dev_prompts_come_before_the_fit_prompts():
    splits = [prompt["id"].partition("-")[0] for prompt in _build().capture]

    dev = sum(QUOTAS.dev.values())
    assert splits[:dev] == ["dev"] * dev
    assert set(splits[dev:]) == {"fit"}


def test_no_prompt_is_in_two_lists():
    sets = _build()

    texts = [_text(prompt) for prompt in sets.capture + sets.heldout_code + sets.heldout_chat]
    assert len(set(texts)) == len(texts)
    ids = [prompt["id"] for prompt in sets.capture + sets.heldout_code + sets.heldout_chat]
    assert len(set(ids)) == len(ids)


def test_all_tasks_of_a_crate_land_in_one_split():
    quotas = Quotas(
        fit={"rs-ss-code_generation": 600, "rs-ss-bug_detection": 600},
        dev={"rs-ss-code_generation": 8, "rs-ss-bug_detection": 8},
        heldout={"rs-ss-code_generation": 5, "rs-ss-bug_detection": 5},
    )
    rows = _strandset(crates=400, per_crate=3, category="code_generation")
    # The same crates again under the other category: a crate is one family whatever the task.
    for number, row in enumerate(list(rows)):
        rows.append(
            {
                "crate_name": row["crate_name"],
                "task_category": "bug_detection",
                "input_data": repr({"buggy_code": f"let v{number} = 1;", "code_context": ""}),
            }
        )
    crate_of = {}
    for row in rows:
        fields = ast.literal_eval(row["input_data"])
        crate_of[render_strandset(category=row["task_category"], fields=fields)] = row["crate_name"]

    sets = build_sets(
        magicoder_rows=[], strandset_rows=rows, chat_rows=[], seed_prompts=[], quotas=quotas, seed=SEED
    )

    splits = {}
    for prompt in sets.capture + sets.heldout_code:
        splits.setdefault(crate_of[_text(prompt)], set()).add(prompt["id"].partition("-")[0])
    assert len(splits) > 100
    assert all(len(found) == 1 for found in splits.values())
    assert {split for found in splits.values() for split in found} == {"fit", "dev", "heldout"}


def test_every_prefix_of_the_fit_order_holds_each_stratum_in_proportion():
    fit = [_stratum(prompt)[1] for prompt in _build().capture if prompt["id"].startswith("fit-")]

    total = len(fit)
    for stop in range(1, total + 1):
        for stratum, quota in QUOTAS.fit.items():
            assert abs(fit[:stop].count(stratum) - stop * quota / total) <= 1, (stop, stratum)


def test_the_lists_do_not_depend_on_the_order_of_the_source_rows():
    inputs = _inputs()
    shuffled = {name: list(rows) for name, rows in inputs.items()}
    for name in ("magicoder_rows", "strandset_rows", "chat_rows"):
        random.Random(3).shuffle(shuffled[name])

    assert _build(**shuffled) == _build()


def test_another_seed_picks_other_prompts():
    first = {prompt["id"] for prompt in _build().capture}
    second = {prompt["id"] for prompt in _build(seed=SEED + 1).capture}

    assert first != second


def test_a_repeated_source_row_gives_one_prompt():
    inputs = _inputs()

    sets = _build(magicoder_rows=inputs["magicoder_rows"] * 2)

    assert sets[:3] == _build()[:3]
    assert sets.counts["skipped"]["repeated"] == len(inputs["magicoder_rows"]) - 50


def test_a_prompt_over_the_length_cap_is_left_out_and_counted():
    long_code = [{"lang": "python", "problem": "x" * (MAX_PROMPT_CHARS + 1) + str(i)} for i in range(5)]
    long_chat = [
        {"domain": "chat", "group": f"long:{i}", "text": f"{BOS}{USER}{'y' * MAX_CHAT_CHARS}{i}{ASSISTANT}<think>"}
        for i in range(4)
    ]
    inputs = _inputs()

    sets = _build(
        magicoder_rows=inputs["magicoder_rows"] + long_code, chat_rows=inputs["chat_rows"] + long_chat
    )

    assert sets.capture == _build().capture
    assert sets.counts["skipped"]["over the length cap"] == 9
    assert all(len(_text(prompt)) <= MAX_CHAT_CHARS for prompt in sets.capture + sets.heldout_chat)


def test_rows_that_are_no_prompt_are_counted_by_reason():
    inputs = _inputs()
    broken = [
        {"crate_name": "c", "task_category": "code_generation", "input_data": "{not a literal"},
        {"crate_name": "c", "task_category": "function_naming", "input_data": repr({"code": "x", "code_context": ""})},
    ]
    other_domain = [{"domain": "math", "group": "m:1", "text": f"{BOS}{USER}2+2{ASSISTANT}<think>"}]

    sets = _build(
        strandset_rows=inputs["strandset_rows"] + broken, chat_rows=inputs["chat_rows"] + other_domain
    )

    assert sets.capture == _build().capture
    assert sets.counts["skipped"]["unreadable task"] == 1
    assert sets.counts["skipped"]["no template"] == 1
    assert sets.counts["skipped"]["other language or domain"] == 50 + 1


def test_a_source_too_small_for_its_quota_is_refused_by_name():
    quotas = QUOTAS._replace(fit={**QUOTAS.fit, "rs-mc": 5000})

    with pytest.raises(PromptSetError, match=r"fit rs-mc: 5000 wanted, \d+ available"):
        _build(quotas=quotas)


def test_capture_prompts_are_sampled_or_greedy_and_held_out_ones_sampled():
    sets = _build()

    kinds = [prompt["sampling"] for prompt in sets.capture]
    assert all(kind in (SAMPLED, GREEDY) for kind in kinds)
    assert 0 < kinds.count(GREEDY) < len(kinds) / 2
    assert all(prompt["max_tokens"] == 1024 for prompt in sets.capture)
    assert all(prompt["sampling"] == SAMPLED for prompt in sets.heldout_code[1:] + sets.heldout_chat)
    assert all(prompt["max_tokens"] == 512 for prompt in sets.heldout_code[1:] + sets.heldout_chat)


def _write_sources(*, tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    inputs = _inputs()
    paths = {name: tmp_path / name for name in ("magicoder.parquet", "strandset.parquet", "chat.jsonl", "seed.jsonl")}
    parquet.write_table(pyarrow.Table.from_pylist(inputs["magicoder_rows"]), paths["magicoder.parquet"])
    parquet.write_table(pyarrow.Table.from_pylist(inputs["strandset_rows"]), paths["strandset.parquet"])
    paths["chat.jsonl"].write_text("".join(json.dumps(row) + "\n" for row in inputs["chat_rows"]))
    paths["seed.jsonl"].write_text("".join(json.dumps(row) + "\n" for row in inputs["seed_prompts"]))
    return paths


def _argv(*, paths, out):
    return [
        "--magicoder",
        str(paths["magicoder.parquet"]),
        "--strandset",
        str(paths["strandset.parquet"]),
        "--chat-corpus",
        str(paths["chat.jsonl"]),
        "--heldout-seed",
        str(paths["seed.jsonl"]),
        "--out",
        str(out),
        "--seed",
        str(SEED),
    ]


def test_the_command_writes_lists_the_capture_client_loads_and_a_manifest_of_them(tmp_path):
    paths = _write_sources(tmp_path=tmp_path)
    out = tmp_path / "sets"

    assert main(_argv(paths=paths, out=out), quotas=QUOTAS) == 0

    sets = _build()
    for name, expected in (
        ("capture.jsonl", sets.capture),
        ("heldout-code.jsonl", sets.heldout_code),
        ("heldout-chat.jsonl", sets.heldout_chat),
    ):
        loaded = load_prompts(out / name)
        assert [prompt._asdict() for prompt in loaded] == expected, name
    manifest = json.loads((out / "manifest.json").read_text())
    assert sorted(path.name for path in out.iterdir()) == sorted([*manifest["outputs"], "manifest.json"])
    assert manifest["outputs"]["capture.jsonl"] == {
        "prompts": len(sets.capture),
        "sha256": file_sha256(out / "capture.jsonl"),
    }
    assert manifest["inputs"]["magicoder"] == {
        "path": str(paths["magicoder.parquet"]),
        "sha256": file_sha256(paths["magicoder.parquet"]),
    }
    assert manifest["seed"] == SEED
    assert manifest["counts"] == sets.counts
    assert manifest["quotas"] == QUOTAS._asdict()


def test_the_command_refuses_an_output_directory_that_exists(tmp_path, capsys):
    paths = _write_sources(tmp_path=tmp_path)
    out = tmp_path / "sets"
    out.mkdir()

    assert main(_argv(paths=paths, out=out), quotas=QUOTAS) == 2

    assert "exists" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_the_command_leaves_no_output_when_a_quota_cannot_be_met(tmp_path, capsys):
    paths = _write_sources(tmp_path=tmp_path)
    out = tmp_path / "sets"

    assert main(_argv(paths=paths, out=out), quotas=QUOTAS._replace(fit={"py-mc": 9000})) == 2

    assert "fit py-mc: 9000 wanted" in capsys.readouterr().err
    assert not out.exists()
