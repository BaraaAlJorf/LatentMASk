"""Card runtime with fixed schedules or bounded walks.
Question chains interrupt both modes. Delegation resumes the caller's same visit.
Ordinary query replies start a new visit. Three errors omit an agent per stay.
No goals, end-turn action, memory tools or information-access tools are used.
"""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

from data.data_utils import EHR_VARIABLES, MODALITIES, LABEL_KEYS, PROBABILITY_KEYS, get_modality_view
from tools import (AGGREGATE, SCHEDULE, TOOL_NAMES, Toolbox, check_fields,
                   generation_settings, nonempty_text, resolve_card_layout)

CARD_FIELDS = {"schema_version", "name", "description", "execution_mode", "entry_agent", "agents", "edges",
               "aggregation", "schedule", "schedule_repeats", "early_consensus", "provenance" , "communication", "latent_content"}
AGENT_FIELDS = {"id", "tools", "data_access", "max_rounds", "initial_reads", "generation", "system_access", "missingness_access", "memory_access"}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def validate_system_card(card, args):
    card = resolve_card_layout(card, args)
    if isinstance(card, dict) and card.get("execution_mode") == "latent_baseline":
        from tools import validate_card
        return validate_card(card, args)
    if isinstance(card, dict) and card.get("execution_mode") == "communication_vectors":
        from tools import validate_vector_card
        return validate_vector_card(card, args)
    if isinstance(card, dict) and card.get("execution_mode") == "text_communication":
        from tools import validate_text_communication_card
        return validate_text_communication_card(card, args)
    if isinstance(card, dict) and card.get("execution_mode") in {"latent", "latent_mas_paper"}:
        raise ValueError("Use the current proposal or baseline cards in System_Cards.")
    card = deepcopy(card)
    check_fields(card, CARD_FIELDS, "system card", {"name", "agents"})
    nonempty_text(card["name"], "system name")
    if card.get("schema_version", 3) != 3:
        raise ValueError("Use the updated schema_version=3 cards.")
    card["schema_version"] = 3
    mode = card.setdefault("execution_mode", "bounded_walk")
    if mode not in {"bounded_walk", "schedule"}:
        raise ValueError("execution_mode must be bounded_walk or schedule.")
    if card.setdefault("aggregation", "mean") != "mean":
        raise ValueError("Aggregation must be the mean of all permitted predictors.")
    communication = card.get("communication", "text")
    
    if communication != "text" or "latent_content" in card:
        raise ValueError("Text cards use communication=text; use current baseline cards for latent methods.")
    agents = card["agents"]
    if not isinstance(agents, list) or not agents:
        raise ValueError("agents must be a nonempty list.")
    if args.agent_temperatures is not None and len(args.agent_temperatures) != len(agents):
        raise ValueError("Supply one CLI temperature per card agent.")
    empty_patient = {"available_modalities": [], "ehr_data": {"variables": list(EHR_VARIABLES), "rows": []},
                     "ehr_settings": {"method": args.ehr_serialization, "max_hours": args.ehr_max_hours, "max_lines": args.ehr_max_lines}}
    by_id = {}
    for index, agent in enumerate(agents):
        check_fields(agent, AGENT_FIELDS, "agent", {"id", "tools"})
        agent_id = nonempty_text(agent["id"], "agent ID")
        if agent_id != agent["id"]:
            raise ValueError("Agent IDs must not have leading or trailing whitespace.")
        if agent_id in by_id or agent_id in {AGGREGATE, SCHEDULE}:
            raise ValueError(f"Duplicate or reserved agent ID: {agent_id}")
        tools = agent["tools"]
        if not isinstance(tools, list) or any(not isinstance(name, str) for name in tools) or len(set(tools)) != len(tools) or set(tools) - TOOL_NAMES:
            raise ValueError(f"Unknown or duplicate tools for {agent_id}.")
        if "delegate" in tools and "answer" not in tools:
            raise ValueError("An agent with delegate must also be able to answer its caller.")
        agent.setdefault("data_access", {})
        check_fields(agent["data_access"], MODALITIES, "data_access")
        for modality, partition in agent["data_access"].items():
            if modality not in args.modalities:
                raise ValueError(f"{agent_id} requests globally disabled modality {modality}.")
            get_modality_view(empty_patient, modality, partition)
        _positive_integer(agent.setdefault("max_rounds", 3), "max_rounds")
        if agent.setdefault("system_access", "local") not in {"local", "full"}:
            raise ValueError("system_access must be local or full.")
        for access in ("memory_access", "missingness_access"):
            if not isinstance(agent.setdefault(access, False), bool):
                raise ValueError(access + " must be boolean.")
        reads = agent.setdefault("initial_reads", list(agent["data_access"]))
        if not isinstance(reads, list) or any(not isinstance(key, str) for key in reads) or len(set(reads)) != len(reads):
            raise ValueError("initial_reads must be a list of unique modality IDs.")
        if set(reads) - set(agent["data_access"]):
            raise ValueError("initial_reads must match the agent data_access permissions.")
        generation_settings(args, agent, index)
        by_id[agent_id] = agent
    if not any("predict" in agent["tools"] for agent in agents):
        raise ValueError("At least one agent must have predict permission.")
    edges = card.setdefault("edges", [])
    if not isinstance(edges, list):
        raise ValueError("edges must be a list of [sender, target] pairs.")
    seen = set()
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or any(not isinstance(key, str) or key not in by_id for key in edge):
            raise ValueError("Each edge must connect two declared agent IDs.")
        if edge[0] == edge[1] or tuple(edge) in seen:
            raise ValueError("Self edges and duplicate edges are not permitted.")
        seen.add(tuple(edge))
    if mode == "bounded_walk":
        if any(key in card for key in ("schedule", "schedule_repeats", "early_consensus")):
            raise ValueError("Schedule options belong to execution_mode=schedule.")
        if card.get("entry_agent") not in by_id:
            raise ValueError("bounded_walk requires a declared entry_agent.")
    else:
        schedule = card.get("schedule")
        if not isinstance(schedule, list) or not schedule or any(not isinstance(key, str) or key not in by_id for key in schedule):
            raise ValueError("schedule must be a nonempty ordered list of declared agent IDs.")
        if set(by_id) - set(schedule):
            raise ValueError("Every declared agent must appear in the schedule.")
        _positive_integer(card.setdefault("schedule_repeats", 1), "schedule_repeats")
        if not isinstance(card.setdefault("early_consensus", False), bool):
            raise ValueError("early_consensus must be true or false.")
        if "entry_agent" in card and card["entry_agent"] != schedule[0]:
            raise ValueError("For schedule mode, entry_agent must equal the first scheduled agent.")
        card["entry_agent"] = schedule[0]
    return card


def resolve_system_card(args):
    with Path(args.system_card).expanduser().open(encoding="utf-8-sig") as handle:
        return validate_system_card(json.load(handle), args)


class AgentArchitecture:
    def __init__(self, args, model, processor, system_card):
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_system_card(system_card, args)
        self.tools = Toolbox(args, model, processor, self.system_card)
        self.training = False

    def train(self, mode=True):
        self.training = bool(mode)
        self.model.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def _begin_visit(self, state, agent_id, reason):
        private = state["agents"][agent_id]
        if self.tools.visit_capacity(state, agent_id) < 1:
            raise RuntimeError("No visit capacity for " + agent_id)
        state["active_agent"] = agent_id
        private["rounds_used"] += 1
        private["actions_used"] = 0
        private["visit_start"] = private["last_seen"]
        self.tools.initialize(state, agent_id)
        self.tools.event(state, "visit_started", agent_id, reason=reason, budget=self.tools.budget(state, agent_id))

    def _finish_visit(self, state, agent_id):
        private = state["agents"][agent_id]
        private["last_seen"] = len(private["messages"])
        self.tools.event(state, "visit_completed", agent_id)

    def _enter_finalization(self, state, reason):
        if state["query_stack"]:
            raise RuntimeError("Cannot finalize an open question chain.")
        state["walk_stop_reason"] = reason
        state["phase"] = "finalization"
        state["final_queue"] = [key for key in self.tools.predictors
            if not state["agents"][key]["omitted"] and not self.tools.prediction_current(state, key)]

    def _finish(self, state):
        probability, values = self.tools.aggregate(state)
        state["phase"] = "completed"
        label_key, prob_key = LABEL_KEYS[self.args.task], PROBABILITY_KEYS[self.args.task]
        self.tools.event(state, "stay_completed", prediction_available=probability is not None)
        return {"stay_id": state["patient"]["stay_id"], "subject_id": state["patient"].get("subject_id"),
            **({"sample_id": str(state["patient"]["sample_id"]), "prediction_hour": state["patient"]["prediction_hour"]} if "sample_id" in state["patient"] else {}),
            "task": self.args.task, "prediction_available": probability is not None,
            "prediction_failure": None if probability is not None else "No valid predictor remained.",
            "predictions": {label_key: int(probability >= .5) if probability is not None else None, prob_key: probability},
            "agent_probabilities": values, "predictor_ids": list(self.tools.predictors),
            "omitted_agents": [key for key, p in state["agents"].items() if p["omitted"]],
            "agent_rounds_used": {key: p["rounds_used"] for key,p in state["agents"].items()},
            "agent_actions_used": {key: p["total_actions"] for key,p in state["agents"].items()},
            "total_tool_actions": state["total_actions"], "execution_mode": self.system_card["execution_mode"],
            "stop_reason": state["walk_stop_reason"], "pending_queries": [],
            "question_chains": deepcopy(list(state["queries"].values())), "traces": state["events"],
            "available_modalities": state["patient"]["available_modalities"],
            "complete_case": state["patient"]["complete_case"],
            "ehr_truncated": state["patient"].get("ehr_truncated", False),
            "communication": self.system_card.get("communication", "text")}

    def _advance(self, state):
        while True:
            current = state["active_agent"]
            if state["query_stack"]:
                if not current or not self.tools.pending_queries(state, current):
                    raise RuntimeError("Question owner and active agent differ.")
                return None
            if state["phase"] == "finalization":
                while state["final_queue"]:
                    key = state["final_queue"][0]
                    if self.tools.prediction_current(state, key) or state["agents"][key]["omitted"]:
                        state["final_queue"].pop(0)
                        continue
                    if current != key:
                        if self.tools.visit_capacity(state, key) < 1:
                            state["agents"][key]["omitted"] = True
                            self.tools.event(state, "agent_omitted", key, reason="No remaining prediction visit")
                            continue
                        self._begin_visit(state, key, "final_prediction")
                    return None
                return self._finish(state)
            if self.system_card["execution_mode"] == "schedule" and current is None:
                if state["schedule_cursor"] >= len(self.tools.full_schedule):
                    self._enter_finalization(state, "schedule_complete")
                    continue
                key = self.tools.full_schedule[state["schedule_cursor"]]
                if self.tools.visit_capacity(state, key) < 1:
                    state["schedule_cursor"] += 1
                    continue
                self._begin_visit(state, key, "scheduled")
                current = key
            if current is None:
                self._enter_finalization(state, "walk_complete")
                continue
            choices = self.tools.available_actions(state, current)
            if not choices:
                if self.system_card["execution_mode"] == "schedule":
                    self._finish_visit(state, current)
                    state["active_agent"] = None
                    state["schedule_cursor"] += 1
                else:
                    self._enter_finalization(state, "dead_end")
                continue
            return None

    def _consensus(self, state):
        return (not state["query_stack"] and all(self.tools.prediction_current(state,key) for key in self.tools.predictors)
                and len({state["agents"][key]["probability"] >= .5 for key in self.tools.predictors}) == 1)

    def _handoff(self, state, agent_id, output):
        if output is None:
            output = self.tools.omit(state, agent_id)
            if output is None:
                if self.system_card["execution_mode"] == "schedule" and state["phase"] != "finalization":
                    state["schedule_cursor"] += 1
                    state["active_agent"] = None
                elif state["phase"] != "finalization":
                    neighbours = self.tools.neighbours(state, agent_id)
                    if neighbours:
                        self._begin_visit(state, neighbours[0], "bypass_omitted_agent")
                    else:
                        self._enter_finalization(state, "agent_omitted")
                return
        tool, target = output["tool"], output["target"]
        if tool == "delegate":
            self.tools.event(state, "visit_suspended", agent_id)
            self._begin_visit(state, target, "delegated_question")
            return
        self._finish_visit(state, agent_id)
        if tool == "answer" and output.get("resume_same_visit"):
            state["active_agent"] = target
            self.tools.event(state, "visit_resumed", target)
        elif tool in {"query", "answer"}:
            self._begin_visit(state, target, "question_received" if tool == "query" else "question_return")
        elif state["phase"] == "finalization":
            state["final_queue"].pop(0)
            state["active_agent"] = None
        elif self.system_card["execution_mode"] == "schedule":
            state["active_agent"] = None
            state["schedule_cursor"] += 1
            if self.system_card["early_consensus"] and self._consensus(state):
                self._enter_finalization(state, "consensus")
        elif target in self.tools.agents and self.tools.visit_capacity(state, target):
            self._begin_visit(state, target, "targeted_handoff")
        else:
            self._enter_finalization(state, "walk_complete")

    def predict_batch(self, batch):
        ids = [str(p.get("sample_id", p["stay_id"])) for p in batch]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate prediction example IDs in a batch.")
        self.tools.batch_usage = {}
        states = [self.tools.new_state(p) for p in batch]
        results = {}
        try:
            if self.system_card["execution_mode"] == "bounded_walk":
                for state in states:
                    self._begin_visit(state, self.system_card["entry_agent"], "entry")
            while len(results) < len(states):
                groups = defaultdict(list)
                for state in states:
                    key = state["sample_id"]
                    if key in results:
                        continue
                    result = self._advance(state)
                    if result is not None:
                        results[key] = result
                    else:
                        groups[state["active_agent"]].append(state)
                for agent_id, group in groups.items():
                    actions = self.tools.choose_actions(group, agent_id)
                    outputs = self.tools.execute_batch(group, agent_id, actions)
                    for state, output in zip(group, outputs):
                        self._handoff(state, agent_id, output)
        except Exception as error:
            for state in states:
                if state["sample_id"] not in results:
                    self.tools.event(state, "stay_failed", state["active_agent"], error_type=type(error).__name__, error=str(error))
            raise
        self.last_batch_usage = dict(self.tools.batch_usage)
        return [results[key] for key in ids]



def build_architecture(args, model, processor, system_card=None):
    card = system_card if system_card is not None else resolve_system_card(args)
    if card.get("execution_mode") == "latent_baseline":
        from tools import BaselineArchitecture
        return BaselineArchitecture(args, model, processor, card)
    if card.get("execution_mode") == "communication_vectors":
        from tools import VectorArchitecture
        return VectorArchitecture(args, model, processor, card)
    if card.get("execution_mode") == "text_communication":
        from tools import TextCommunicationArchitecture
        return TextCommunicationArchitecture(args, model, processor, card)
    return AgentArchitecture(args, model, processor, card)
