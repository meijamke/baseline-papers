from babr.topology import (
    TOPOLOGIES,
    escalation_costs,
    make_chain_topology,
    nodes_of,
    reachable_states,
    state_successors,
)
from babr.cost import COST


def test_fixed_chain_states():
    topo = TOPOLOGIES["T3_3B_14B_70B_GPT"]
    states = reachable_states(topo)
    assert ("3B",) in states
    assert ("3B", "14B") in states
    assert ("3B", "14B", "70B") in states
    assert ("3B", "14B", "70B", "GPT") in states
    assert len(states) == 4


def test_skip_dag_has_more_states():
    chain = TOPOLOGIES["T3_3B_14B_70B_GPT"]
    dag = TOPOLOGIES["T5_full_skip_DAG"]
    assert len(reachable_states(dag)) > len(reachable_states(chain))
    # the skip edge 3B -> GPT exists as a 2-node path state
    assert ("3B", "GPT") in reachable_states(dag)


def test_state_successors_append_only():
    topo = TOPOLOGIES["T5_full_skip_DAG"]
    succ = state_successors(topo, ("3B",))
    assert ("3B", "14B") in succ
    assert ("3B", "70B") in succ
    assert ("3B", "GPT") in succ


def test_reverse_topological_order():
    topo = TOPOLOGIES["T5_full_skip_DAG"]
    states = reachable_states(topo)
    lens = [len(s) for s in states]
    assert lens == sorted(lens, reverse=True)


def test_make_chain_topology():
    topo = make_chain_topology(["3B", "14B", "GPT"])
    assert topo.start == "3B"
    assert ("3B", "14B", "GPT") in reachable_states(topo)
    assert nodes_of(topo) == ["14B", "3B", "GPT"]


def test_escalation_costs_excludes_start():
    topo = TOPOLOGIES["T3_3B_14B_70B_GPT"]
    costs = escalation_costs(topo)
    assert costs == sorted([COST["14B"], COST["70B"], COST["GPT"]])