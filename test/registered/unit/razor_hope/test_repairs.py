import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_review import check
from razor_repair_run import verify


def test_evidence(tmp_path):
    def act(**kwargs):
        return dict(role="assistant",tool_calls=[dict(function=dict(name="bash",arguments=kwargs))])
    def output(content):
        return dict(role="tool",content=content)
    command = act(command="pytest test_module.py")
    rows = [command,output("1 failed"),act(command="view"),output("inspection"),
            act(command="str_replace",path="module.py",old_str="a",new_str="b"),output("The file was edited"),
            command,output("1 passed")]
    assert check(rows,0,4,6)[1]=="module.py"
    for i,bad in [(1,output("1 passed")),(6,act(command="pytest other.py")),
                  (4,act(command="str_replace",path="test_module.py",old_str="a",new_str="b")),
                  (7,output("1 passed, 1 failed"))]:
        with pytest.raises(ValueError):
            check(rows[:i]+[bad]+rows[i+1:],0,4,6)
    assert verify(tmp_path,[],"pin") is None
