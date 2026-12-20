"""The token-ID role endpoint cannot be selected without a trusted template."""

import pytest

from shieldtorch import run_qwen2


def _entry(*args):
    return ["missing-model", "--trusted-manifest", "missing-manifest", *args]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--user-ids", "[3]"], "requires --system-ids"),
        (["--input-ids", "[3]", "--role-policy", "strip"], "role options require --user-ids"),
        (["--input-ids", "[3]", "--user-ids", "[3]"], "not allowed with argument"),
        (["--input-ids", "[3]", "--prefill-seed", str(2**64)], "must fit in uint64"),
        (["--user-ids", "[true]"], "nonnegative int64 IDs"),
    ],
)
def test_role_cli_rejects_bad_options_before_opening_bundle(arguments, expected, capsys):
    with pytest.raises(SystemExit) as exc:
        run_qwen2.main(_entry(*arguments))
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err


def test_template_parser_rejects_duplicate_fields(tmp_path):
    p = tmp_path / "roles.json"
    p.write_text('{"vocab_size": 16, "vocab_size": 24}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate token role template"):
        run_qwen2._load_role_template(p)


def test_guarded_cli_assembles_separate_payloads_in_native_code(tmp_path, capsys):
    import json
    from test_shieldtorch_qwen_roundtrip import _fixture

    bundle, manifest, _, _ = _fixture(tmp_path, tied=True)
    template = tmp_path / "roles.json"
    template.write_text(json.dumps({
        "vocab_size": 13, "reserved_ids": [1, 2, 3],
        "system_prefix": [1, 8], "system_to_user": [2, 1, 9], "user_to_assistant": [2, 1, 10],
    }), encoding="utf-8")
    args = [str(bundle), "--trusted-manifest", str(manifest), "--prefill-seed", "1",
            "--max-new-tokens", "2"]
    expected = [1, 8, 4, 2, 1, 9, 6, 7, 2, 1, 10]
    assert run_qwen2.main([*args, "--input-ids", json.dumps(expected)]) == 0
    direct = json.loads(capsys.readouterr().out)
    roles = [*args, "--system-ids", "[4]", "--user-ids", "[6,2,7]",
             "--trusted-role-template", str(template)]
    assert run_qwen2.main([*roles, "--role-policy", "strip"]) == 0
    guarded = json.loads(capsys.readouterr().out)
    assert set(direct) == {"token_ids", "new_token_ids"}
    assert direct["token_ids"] == expected + direct["new_token_ids"]
    assert guarded == {"new_token_ids": direct["new_token_ids"]}
    with pytest.raises(SystemExit) as exc:
        run_qwen2.main([*roles, "--role-policy", "reject"])
    assert exc.value.code == 2
    rejected = capsys.readouterr()
    assert not rejected.out and "reserved" in rejected.err
