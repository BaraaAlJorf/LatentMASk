"""Frozen agent tools with separate selection/execution prompts.
Automatic access: assigned data, optional system map, missingness and private history.
Only query/delegate/answer/summarize/predict are selectable. Question chains use
at most three forward edges. Delegation suspends and resumes the same visit.
Three consecutive invalid outputs omit an agent for that stay. OOM is fatal.
Clinical execution excludes selection menus, generation settings and routing rules.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np

from backbones import generate_response, generate_yes_no_probability, is_oom_error
from data.data_utils import EHR_VARIABLES, MODALITIES, get_modality_view

AGGREGATE = "__aggregate__"
SCHEDULE = "__schedule__"
TERMINAL_TOOLS = {"summarize", "query", "answer", "predict"}
TOOL_SPECS = {
    "summarize": ("Send a concise summary to another agent.", {}),
    "query": ("Ask another agent a question and await its answer.", {}),
    "delegate": ("Adapt the received question for another agent, then resume this visit on its reply.", {"query_id": "Optional current question ID."}),
    "answer": ("Answer the received question to its immediate caller.", {"query_id": "Optional current question ID."}),
    "predict": ("Make the task prediction with the Yes/No scorer.", {}),
}
TOOL_NAMES = set(TOOL_SPECS) | {"cot"}
TASKS = {
    "mortality": "Does this patient die in the hospital?",
    "los": "Will this patient stay in the ICU for more than 7 days?",
    "mortality24": "Will this patient die during this ICU stay?",
    "aki": "Has this patient developed acute kidney injury within the past 6 hours, or will they develop it within the next 6 hours?",
    "sepsis": "Has this patient developed sepsis within the past 6 hours, or will they develop it within the next 6 hours?",
}
STAY_LEVEL_TASKS = {
    "aki": "Will this patient develop acute kidney injury during the remainder of this ICU stay?",
    "sepsis": "Will this patient develop sepsis during the remainder of this ICU stay?",
}


def task_question(task, args=None, patient=None):
    stay_level = bool(getattr(args, "stay_level_landmark", None)) or (
        isinstance(patient, dict) and bool((patient.get("input_window") or {}).get("end_inclusive"))
    )
    if stay_level and task in STAY_LEVEL_TASKS:
        return STAY_LEVEL_TASKS[task]
    return TASKS[task]
MODALITY_NAMES = {"ehr": "Electronic health records", "cxr": "Chest X-ray", "rr": "Radiology reports", "ps": "Patient summary", "dx": "Diagnoses"}


def nonempty_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text.")
    return value.strip()


def check_fields(value, allowed, name, required=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    if set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"Invalid fields for {name}; allowed={sorted(allowed)}, required={sorted(required)}.")


def json_object(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("Incomplete JSON response.")
        text = "\n".join(lines[1:-1])
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError(f"Nonstandard JSON number: {value}")
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def generation_settings(args, agent, index=0):
    temperatures = args.agent_temperatures
    config = {"do_sample": args.do_sample, "temperature": temperatures[index] if temperatures is not None else args.temperature,
              "top_p": args.top_p, "top_k": args.top_k, "max_new_tokens": args.max_new_tokens}
    override = agent.get("generation", {})
    check_fields(override, config, "generation")
    config.update(override)
    if not isinstance(config["do_sample"], bool):
        raise ValueError("do_sample must be true or false.")
    for key in ("temperature", "top_p"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid generation {key}.")
    if config["top_p"] > 1:
        raise ValueError("top_p must be at most 1.")
    for key, minimum in (("top_k", 0), ("max_new_tokens", 1)):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid generation {key}.")
    if not config["do_sample"] and set(override) & {"temperature", "top_p", "top_k"}:
        raise ValueError("Agent sampling parameters require do_sample=true.")
    return config


class Toolbox:
    def __init__(self, args, model, processor, system_card):
        self.args, self.model, self.processor = args, model, processor
        self.card = deepcopy(system_card)
        self.agents = {a["id"]: a for a in self.card["agents"]}
        self.edges = {tuple(edge) for edge in self.card["edges"]}
        self.predictors = [key for key, a in self.agents.items() if "predict" in a["tools"]]
        self.full_schedule = self.card.get("schedule", []) * self.card.get("schedule_repeats", 1)
        self.root = Path(args.output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.trace_path = Path(getattr(args, "trace_events_path", self.root / "trace_events.jsonl"))
        self.calls_path = Path(getattr(args, "model_calls_path", self.root / "model_calls.jsonl"))
        self.image_refs = {}

    def new_state(self, patient):
        state = {"stay_id": str(patient["stay_id"]),
            "sample_id": str(patient.get("sample_id", patient["stay_id"])),
            "patient": {k: v for k, v in patient.items() if k not in {"labels", "label", "ground_truth"}},
            "phase": "walk", "active_agent": None, "schedule_cursor": 0,
            "events": [], "queries": {}, "query_stack": [], "final_queue": [],
            "walk_stop_reason": None, "total_actions": 0,
            "agents": {key: {"rounds_used": 0, "actions_used": 0, "total_actions": 0,
                "initialized": False, "views": {}, "history": [], "messages": [],
                "last_seen": 0, "visit_start": 0, "failures": 0, "omitted": False,
                "missingness_information": None, "context_version": 0,
                "prediction_context_version": -1, "probability": None} for key in self.agents}}
        self.event(state, "stay_started", task=self.args.task, execution_mode=self.card["execution_mode"])
        return state

    def round_limit(self, agent_id):
        return self.agents[agent_id]["max_rounds"]

    def visit_capacity(self, state, agent_id):
        private = state["agents"][agent_id]
        return 0 if private["omitted"] else max(0, self.round_limit(agent_id) - private["rounds_used"])

    def rounds_remaining(self, state, agent_id):
        left = self.visit_capacity(state, agent_id)
        if self.card["execution_mode"] == "schedule" and not state["query_stack"]:
            left = min(left, self.full_schedule[state["schedule_cursor"]+1:].count(agent_id))
        return left

    def neighbours(self, state, agent_id):
        return [key for key in self.agents if (agent_id, key) in self.edges
                and self.visit_capacity(state, key) > 0]

    def pending_queries(self, state, agent_id):
        if not state["query_stack"]:
            return []
        q = state["queries"][state["query_stack"][-1]]
        return [q] if q["owner"] == agent_id else []

    def _query(self, state, agent_id, query_id=None):
        pending = self.pending_queries(state, agent_id)
        if len(pending) != 1 or (query_id is not None and pending[0]["id"] != query_id):
            raise ValueError("This agent does not own that question.")
        return pending[0]

    def query_targets(self, state, agent_id, delegated=False):
        if state["phase"] == "finalization":
            return []
        # A root query ends its caller's visit. Delegation suspends a handler's
        # existing visit, so returning from delegation does not need another one.
        if not delegated and self.visit_capacity(state, agent_id) < 1:
            return []
        ancestors = {agent_id}
        for query_id in state["query_stack"]:
            q = state["queries"][query_id]
            ancestors.update((q["caller"], q["owner"]))
        if delegated:
            root = state["queries"][state["query_stack"][0]]
            if root["edges_used"] >= self.args.max_query_edges:
                return []
        return [key for key, agent in self.agents.items()
                if (agent_id, key) in self.edges and key not in ancestors
                and "answer" in agent["tools"]
                and self.visit_capacity(state, key) >= 1 + int(key in self.predictors)]

    def available_actions(self, state, agent_id):
        private, agent = state["agents"][agent_id], self.agents[agent_id]
        if private["omitted"]:
            return {}
        pending = self.pending_queries(state, agent_id)
        result = {}
        def add(tool, targets):
            if targets:
                result[tool] = {"description": TOOL_SPECS[tool][0],
                    "arguments": dict(TOOL_SPECS[tool][1]), "target_required": True,
                    "eligible_targets": targets, "ends_turn": tool != "delegate"}
        if pending:
            add("answer", [pending[0]["caller"]])
            if "delegate" in agent["tools"]:
                add("delegate", self.query_targets(state, agent_id, True))
            return result
        if state["query_stack"]:
            raise RuntimeError("Question chain lost its active owner.")
        final = state["phase"] == "finalization" or self.visit_capacity(state, agent_id) == 0
        for tool in agent["tools"]:
            if tool in {"cot", "answer", "delegate"} or (final and agent_id in self.predictors and tool != "predict"):
                continue
            targets = self.neighbours(state, agent_id)
            if tool == "query":
                targets = self.query_targets(state, agent_id)
            elif tool == "predict":
                targets = [AGGREGATE] if state["phase"] == "finalization" else targets + [AGGREGATE]
            add(tool, targets)
        return result

    def budget(self, state, agent_id):
        return {"visit": state["agents"][agent_id]["rounds_used"],
            "visit_limit": self.round_limit(agent_id), "visits_remaining": self.visit_capacity(state, agent_id),
            "handling_question": bool(self.pending_queries(state, agent_id)),
            "question_edges_used": state["queries"][state["query_stack"][0]]["edges_used"] if state["query_stack"] else 0,
            "question_edge_limit": self.args.max_query_edges}

    def initialize(self, state, agent_id):
        private, agent = state["agents"][agent_id], self.agents[agent_id]
        if private["initialized"]:
            return
        data = self._read(state, agent_id, agent["initial_reads"])
        if agent["missingness_access"]:
            private["missingness_information"] = self._missingness(state, agent_id)
        private["initialized"] = True
        self.event(state, "automatic_data_access", agent_id, data=data,
            missingness=private["missingness_information"], counts_towards_actions=False)

    def system_view(self, state, agent_id):
        ids = list(self.agents) if self.agents[agent_id]["system_access"] == "full" else [
            key for key in self.agents if key == agent_id or (agent_id, key) in self.edges or (key, agent_id) in self.edges]
        return [{"id": key, "tools": self.agents[key]["tools"], "data_access": self.agents[key]["data_access"],
            "incoming": [a for a, b in self.edges if b == key and a in ids],
            "outgoing": [b for a, b in self.edges if a == key and b in ids],
            "visits_remaining": self.visit_capacity(state, key)} for key in ids]

    def clinical_context(self, state, agent_id):
        private, agent = state["agents"][agent_id], self.agents[agent_id]
        images, parts = [], ["--- Patient DATA ---"]
        if "prediction_hour" in state["patient"]:
            parts.append(f"Prediction hour: {state['patient']['prediction_hour']}")
        names = {"ps": "Patient Summary", "rr": "Radiology Reports", "ehr": "Electronic Health Records", "dx": "Diagnoses"}
        for mod in ("ps", "rr", "cxr", "ehr", "dx"):
            if mod not in private["views"]:
                continue
            view = private["views"][mod]
            if mod == "cxr":
                if view["image"] is not None:
                    images.append({"type": "image", "image": view["image"]})
                parts.append("Chest X-ray: [" + ("Attached Above" if view["image"] is not None else "Not Available") + "]")
            else:
                parts.append(names[mod] + ":\n" + view["text"])
        messages = private["messages"] if agent["memory_access"] else private["messages"][private["visit_start"]:]
        if messages:
            parts.append("--- QUESTIONS, ANSWERS AND OTHER RECEIVED INFORMATION ---\n" + json.dumps(messages, indent=2))
        if private["missingness_information"] is not None:
            parts.append("--- AVAILABLE MEASUREMENTS ---\n" + json.dumps(private["missingness_information"], indent=2))
        return images, "\n\n".join(parts)

    def prompt(self, state, agent_id, instruction):
        private = state["agents"][agent_id]
        # Target permissions remain enforced in Python. Do not spoon-feed a
        # replacement target after an error; the model sees its configured map.
        menu = {k: {field: v[field] for field in ("description", "arguments", "target_required", "eligible_targets")}
                for k, v in self.available_actions(state, agent_id).items()}
        images, clinical = self.clinical_context(state, agent_id)
        parts = ["Task: " + task_question(self.args.task, self.args, state["patient"]), "Your agent ID: " + agent_id,
            "Available tools:\n" + json.dumps(menu, indent=2),
            "Your data access:\n" + json.dumps(self.agents[agent_id]["data_access"]),
            "System information:\n" + json.dumps(self.system_view(state, agent_id), indent=2),
            "Current limits:\n" + json.dumps(self.budget(state, agent_id)),
            f"To submit a prediction to the final mean, use target {AGGREGATE}. "
            "For predict only, your own agent ID is also accepted as submission to the final mean. "
            "To send a prediction or summary to a neighbor, use that agent's ID. "
            "A received question is answered to its immediate caller. "
            "A visit is one activation of you. Completing a query, answer, summary or prediction hands control off. "
            "On your last ordinary visit, if you can predict, prediction is your only ordinary action. "
            "Normal summaries follow the schedule in scheduled mode and the target in walk mode. "
            "Queries interrupt normal flow. Answers return to the immediate caller. "
            "Delegation pauses your visit; its reply resumes that same visit. "
            f"A question may traverse at most {self.args.max_query_edges} forward edges. At the limit, answer or explain what cannot be determined."]
        if self.pending_queries(state, agent_id):
            q = self._query(state, agent_id)
            parts.append("Current question:\n" + json.dumps({k: q[k] for k in ("id", "caller", "question")}))
        if self.agents[agent_id]["memory_access"] and private["history"]:
            # Clinical messages are already present above; expose action names,
            # targets and failed attempts here without repeating clinical text.
            parts.append("Your action history:\n" + json.dumps([
                {k: v for k, v in entry.items() if k not in {"content_sent", "answer_received"}}
                if "error" not in entry else entry for entry in private["history"]], indent=2))
        parts.extend([clinical, instruction])
        return [{"role": "user", "content": images + [{"type": "text", "text": "\n\n".join(parts)}]}]

    def _invalid(self, state, agent_id, purpose, text, error):
        private = state["agents"][agent_id]
        private["failures"] += 1
        private["history"].append({"action": "invalid_attempt", "stage": purpose,
            "content_sent": text, "error": str(error)})
        self.event(state, "invalid_attempt", agent_id, stage=purpose, raw_output=text,
            error=str(error), consecutive_errors=private["failures"], counts_towards_actions=False)
        if private["failures"] >= self.args.max_invalid_attempts:
            private["omitted"] = True
            self.event(state, "agent_omitted", agent_id, reason="consecutive invalid outputs reached the retry limit")

    def _text(self, states, agent_id, purpose, make_prompt, parse):
        output = [None] * len(states)
        active = [i for i, state in enumerate(states) if not state["agents"][agent_id]["omitted"]]
        while active:
            prompts = []
            for index in active:
                state = states[index]
                prompt = make_prompt(state)
                if self.agents[agent_id]["memory_access"]:
                    errors = [entry for entry in state["agents"][agent_id]["history"]
                              if entry.get("stage") == purpose and "error" in entry]
                    if errors and purpose != "select_tool":
                        prompt[-1]["content"][-1]["text"] += "\n\nYour previous attempts at this step:\n" + json.dumps(errors, indent=2)
                prompts.append(prompt)
            texts = self._call([states[i] for i in active], agent_id, purpose, prompts)
            retry = []
            for index, text in zip(active, texts):
                try:
                    output[index] = parse(states[index], nonempty_text(text, "model output"))
                except (ValueError, PermissionError) as error:
                    self._invalid(states[index], agent_id, purpose, text, error)
                    if not states[index]["agents"][agent_id]["omitted"]:
                        retry.append(index)
            active = retry
        return output

    def validate_action(self, state, agent_id, action):
        check_fields(action, {"tool", "target", "arguments"}, "selection", {"tool"})
        choices = self.available_actions(state, agent_id)
        tool = action["tool"]
        if not isinstance(tool, str) or tool not in choices:
            raise PermissionError("The requested tool is not available now.")
        # Empty arguments carry no extra instruction. Prediction has a unique
        # default destination; communication tools still require a recipient.
        missing_arguments = "arguments" not in action
        arguments = {} if missing_arguments else action["arguments"]
        missing_target = "target" not in action
        if missing_target and tool != "predict":
            raise ValueError(f"A target is required for {tool}.")
        # Predicting locally is an unambiguous request to submit this agent's
        # score. It is not a communication edge back to the same agent.
        target = AGGREGATE if missing_target or (tool == "predict" and action["target"] == agent_id) else action["target"]
        if not isinstance(target, str) or target not in choices[tool]["eligible_targets"]:
            raise PermissionError("The requested target is not permitted for this action.")
        check_fields(arguments, TOOL_SPECS[tool][1], "arguments")
        if tool in {"answer", "delegate"}:
            self._query(state, agent_id, arguments.get("query_id"))
        if missing_arguments:
            self.event(state, "selection_defaults_applied", agent_id,
                tool=tool, defaulted_fields=["arguments"], canonical_arguments={})
        if missing_target or target != action["target"]:
            self.event(state, "prediction_target_normalized", agent_id,
                provided_target=action.get("target"), target_was_missing=missing_target, canonical_target=target)
        action["arguments"] = arguments
        action["target"] = target
        return action

    def choose_actions(self, states, agent_id):
        results = [None] * len(states)
        active = []
        for index, state in enumerate(states):
            choices = self.available_actions(state, agent_id)
            if not choices:
                raise RuntimeError("Dispatcher activated an agent with no legal action.")
            if len(choices) == 1:
                tool, spec = next(iter(choices.items()))
                if len(spec["eligible_targets"]) == 1:
                    results[index] = {"tool": tool, "target": spec["eligible_targets"][0], "arguments": {}}
                    self.event(state, "tool_selected", agent_id, source="automatic_single_choice", selection=results[index])
                    continue
            active.append(index)
        instruction = 'Select one tool and target. Return JSON only: {"tool":"name","target":"agent_id","arguments":{}}. Generate no clinical content in this selection.'
        if active:
            values = self._text([states[i] for i in active], agent_id, "select_tool",
                lambda state: self.prompt(state, agent_id, instruction),
                lambda state, text: self.validate_action(state, agent_id, json_object(text)))
            for index, value in zip(active, values):
                results[index] = value
                if value is not None:
                    self.event(states[index], "tool_selected", agent_id, source="model", selection=value)
        return results

    def _send(self, state, sender, target, kind, data, reply_to=None):
        event = self.event(state, "message_sent", sender, sender=sender, target=target, message_type=kind, data=data)
        source = state["agents"][sender]
        source["messages"].append({"sender": sender, "target": target, "kind": kind, "data": deepcopy(data)})
        source["history"].append({"action": kind, "target": target, "content_sent": deepcopy(data)})
        if target in state["agents"]:
            dest = state["agents"][target]
            dest["messages"].append({"sender": sender, "target": target, "kind": kind, "data": deepcopy(data)})
            dest["context_version"] += 1
            if reply_to is not None:
                dest["history"][reply_to]["answer_received"] = deepcopy(data)
        if kind != "prediction":
            source["context_version"] += 1
        return len(source["history"])-1

    def _close(self, state, agent_id, data, failed=False):
        q = self._query(state, agent_id)
        target = q["caller"]
        q.update(owner=None, responder=agent_id, result=deepcopy(data), completed=True)
        state["query_stack"].pop()
        self._send(state, agent_id, target, "execution_failure" if failed else "answer", data, q["history_index"])
        self.event(state, "question_returned", agent_id, frame=deepcopy(q), resume_same_visit=q["parent_id"] is not None)
        return {"tool": "answer", "target": target, "data": data, "end_turn": True,
                "resume_same_visit": q["parent_id"] is not None}

    def omit(self, state, agent_id):
        state["agents"][agent_id]["omitted"] = True
        if self.pending_queries(state, agent_id):
            q = self._query(state, agent_id)
            return self._close(state, agent_id, {"question": q["question"],
                "execution_error": f"The agent was omitted after {self.args.max_invalid_attempts} consecutive invalid outputs."}, failed=True)
        return None

    def _assess(self, states, agent_id, actions):
        if "cot" not in self.agents[agent_id]["tools"]:
            return [""] * len(states)
        mapping = {id(s): a for s, a in zip(states, actions)}
        def prompt(state):
            action = mapping[id(state)]
            instruction = "Task: " + task_question(self.args.task, self.args, state["patient"]) + "\nMake a concise assessment in 2 to 4 sentences.\nAssessment:"
            if action["tool"] == "predict" and self.args.task == "mortality":
                instruction = "Analyze the patient's condition step by step. Consider vitals, labs, and history. Identify key risk factors for imminent mortality. Keep the reasoning within 2-4 sentences.\nReasoning:"
            elif action["tool"] == "answer":
                instruction += "\nQuestion: " + self._query(state, agent_id)["question"]
            return self.clinical_prompt(state, agent_id, instruction, heading="ANALYSIS", prefix=action["tool"] == "predict")
        return self._text(states, agent_id, "assessment", prompt, lambda s, text: nonempty_text(text, "assessment"))

    def execute_batch(self, states, agent_id, actions):
        results = [None] * len(states)
        for tool in dict.fromkeys(a["tool"] for a in actions if a is not None):
            indices = [i for i, a in enumerate(actions) if a is not None and a["tool"] == tool]
            group, selected = [states[i] for i in indices], [actions[i] for i in indices]
            for state, action in zip(group, selected):
                self.validate_action(state, agent_id, action)
                self.event(state, "tool_started", agent_id, selection=action)
            assessments = self._assess(group, agent_id, selected) if tool in {"predict", "summarize", "answer"} else [""]*len(group)
            alive = [j for j, state in enumerate(group) if not state["agents"][agent_id]["omitted"]]
            group, selected, assessments = ([group[j] for j in alive], [selected[j] for j in alive], [assessments[j] for j in alive])
            positions = [indices[j] for j in alive]
            if not group:
                continue
            lookup = {id(s): (a, assessment) for s, a, assessment in zip(group, selected, assessments)}
            def prompt(state):
                action, assessment = lookup[id(state)]
                target = action["target"]
                question_text = task_question(self.args.task, self.args, state["patient"])
                task = "Task: " + question_text + "\n"
                if tool == "predict":
                    question = question_text
                    if assessment:
                        question = "Based on the analysis above, " + question[0].lower() + question[1:]
                    return self.clinical_prompt(state, agent_id, question + " Answer only using one word - Yes or No\nAnswer: ",
                        assessment, heading="DECISION", prefix=not assessment)
                if tool == "summarize":
                    instruction = task + f"Summarize the provided information in 3 to 4 sentences for {target}. Return the summary only.\nSummary:"
                elif tool == "answer":
                    instruction = task + "Question: " + self._query(state, agent_id)["question"] + '\nReturn JSON only: {"answer":"your answer","answerable":true}. Use false when the provided context cannot answer the question.'
                else:
                    instruction = task + ("Adapt this question; you may narrow, expand or rephrase it: " + self._query(state, agent_id)["question"] if tool == "delegate" else "Write one relevant clinical question.")
                    instruction += "\nRecipient: " + target + "\nRecipient data access: " + json.dumps(self.agents[target]["data_access"]) + "\nReturn the question only.\nQuestion:"
                return self.clinical_prompt(state, agent_id, instruction, assessment)
            def parse(state, text):
                if tool == "answer":
                    value = json_object(text)
                    check_fields(value, {"answer", "answerable"}, "answer", {"answer", "answerable"})
                    nonempty_text(value["answer"], "answer")
                    if not isinstance(value["answerable"], bool):
                        raise ValueError("answerable must be boolean.")
                    return value
                return {"summary" if tool == "summarize" else "question": nonempty_text(text, "content")}
            values = self._call(group, agent_id, "predict", [prompt(s) for s in group], binary=True) if tool == "predict" else self._text(group, agent_id, "execute_"+tool, prompt, parse)
            for index, state, action, value, assessment in zip(positions, group, selected, values, assessments):
                if value is None:
                    continue
                private = state["agents"][agent_id]
                if assessment:
                    value["assessment"] = assessment
                target = action["target"]
                if tool in {"query", "delegate"}:
                    parent = self._query(state, agent_id) if tool == "delegate" else None
                    root = state["queries"][state["query_stack"][0]] if parent else None
                    if root:
                        root["edges_used"] += 1
                    qid = uuid4().hex
                    q = {"id": qid, "caller": agent_id, "owner": target, "question": value["question"],
                        "parent_id": parent["id"] if parent else None, "root_id": root["id"] if root else qid,
                        "original_question": root["original_question"] if root else value["question"],
                        "edges_used": 1 if root is None else None, "completed": False}
                    state["queries"][qid] = q
                    state["query_stack"].append(qid)
                    q["history_index"] = self._send(state, agent_id, target, tool, {"question": value["question"]})
                    self.event(state, "question_opened", agent_id, frame=deepcopy(q))
                    out = {"tool": tool, "target": target, "data": value, "end_turn": tool != "delegate"}
                elif tool == "answer":
                    value["question"] = self._query(state, agent_id)["question"]
                    out = self._close(state, agent_id, value)
                else:
                    if tool == "predict":
                        private["probability"] = value["probability"]
                        private["prediction_context_version"] = private["context_version"]
                    self._send(state, agent_id, target, "prediction" if tool == "predict" else tool, value)
                    out = {"tool": tool, "target": target, "data": value, "end_turn": True}
                private["failures"] = 0
                private["total_actions"] += 1
                private["actions_used"] += 1
                state["total_actions"] += 1
                self.event(state, "tool_completed", agent_id, output=out)
                results[index] = out
        return results

    def prediction_current(self, state, agent_id):
        p = state["agents"][agent_id]
        return not p["omitted"] and p["probability"] is not None and p["prediction_context_version"] == p["context_version"]

    def aggregate(self, state):
        values = {key: state["agents"][key]["probability"] for key in self.predictors if self.prediction_current(state, key)}
        probability = math.fsum(values.values())/len(values) if values else None
        self.event(state, "final_prediction", probability=probability, agent_probabilities=values)
        return probability, values

    def _safe(self, value):
        if isinstance(value, dict):
            return {key: self._safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._safe(item) for item in value]
        if isinstance(value, np.ndarray):
            return {"ndarray_shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, np.generic):
            return value.item()
        if hasattr(value, "size") and hasattr(value, "mode"):
            return {"image_reference": self.image_refs.get(id(value), {"size": list(value.size), "mode": value.mode})}
        return value


    def _append(self, path, value):
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self._safe(value), allow_nan=False) + "\n")
            handle.flush()


    def event(self, state, kind, agent_id=None, **data):
        private = state["agents"].get(agent_id, {})
        record = {"event_id": uuid4().hex, "sequence": len(state["events"]) + 1,
                  "time": datetime.now(timezone.utc).isoformat(), "stay_id": state["stay_id"],
                  "sample_id": state["sample_id"],
                  "phase": state["phase"], "agent_id": agent_id,
                  "round": private.get("rounds_used", 0), "action": private.get("actions_used", 0),
                  "kind": kind, **self._safe(data)}
        self._append(self.trace_path, record)
        state["events"].append(record)
        return record


    def clinical_prompt(self, state, agent_id, instruction, assessment="", heading="TASK", prefix=False):
        images, text = self.clinical_context(state, agent_id)
        if assessment:
            text += "\n\n--- ANALYSIS ---\nModel Reasoning: " + assessment
        text += "\n\n--- " + heading + " ---\n" + instruction
        content = []
        if prefix:
            introduction = "You are an expert ICU risk prediction model."
            if state["patient"].get("source_kind") != "critical_mm":
                introduction += " This patient was just admitted."
            content.append({"type": "text", "text": introduction + "\n\n"})
        content.extend(images)
        content.append({"type": "text", "text": text})
        return [{"role": "user", "content": content}]


    def _stats(self, prompts):
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        output = []
        for prompt in prompts:
            text = "\n".join(part["text"] for message in prompt for part in message["content"] if part["type"] == "text")
            count, problem = None, None
            try:
                count = len(tokenizer.encode(text, add_special_tokens=False))
            except Exception as error:
                if is_oom_error(error):
                    raise
                problem = str(error)
            output.append({"text_characters": len(text), "text_tokens_estimate": count, "token_count_error": problem,
                           "images": sum(part["type"] == "image" for message in prompt for part in message["content"])})
        return output


    def _call(self, states, agent_id, purpose, prompts, binary=False):
        settings = generation_settings(self.args, self.agents[agent_id], list(self.agents).index(agent_id))
        started = time.perf_counter()
        context = {"call_id": uuid4().hex, "agent_id": agent_id, "operation": purpose,
                   "stay_ids": [state["stay_id"] for state in states], "batch_size": len(states),
                   "model_id": self.args.model_id, "budgets": [self.budget(state, agent_id) for state in states],
                   "data_access": self.agents[agent_id]["data_access"], "max_new_tokens": 1 if binary else settings["max_new_tokens"],
                   "read_views": [{key: {"partition": view["access"]["requested_partition"],
                                         "text_characters": len(view["text"]), "has_image": view["image"] is not None}
                                   for key, view in state["agents"][agent_id]["views"].items()} for state in states],
                   "generation": None if binary else settings, "input_truncated_by_tools": False,
                   "protocol": "selection_defaults_v6",
                   "token_count_scope": "Text estimate; excludes native chat template and image expansion tokens."}
        try:
            self._append(self.calls_path, {**context, "status": "started", "prompts": prompts})
            for state, prompt in zip(states, prompts):
                self.event(state, "model_call_started", agent_id, operation=purpose, call_id=context["call_id"], prompt=prompt)
            context["inputs"] = self._stats(prompts)
            if binary:
                tokens, probabilities = generate_yes_no_probability(prompts, self.model, self.processor)
                if len(tokens) != len(states) or len(probabilities) != len(states):
                    raise RuntimeError("Backbone returned an incorrect binary batch size.")
                outputs = []
                for token, value in zip(tokens, probabilities):
                    value = float(value)
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise RuntimeError("Backbone returned an invalid Yes probability.")
                    outputs.append({"probability": value, "prediction": "Yes" if value >= 0.5 else "No", "top_token": str(token)})
            else:
                kwargs = {"do_sample": settings["do_sample"]}
                if settings["do_sample"]:
                    kwargs.update({key: settings[key] for key in ("temperature", "top_p", "top_k")})
                outputs = generate_response(prompts, self.model, self.processor, max_tokens=settings["max_new_tokens"], **kwargs)
                if len(outputs) != len(states):
                    raise RuntimeError("Backbone returned missing or invalid text outputs.")
            if getattr(self.model, "_native_continuous_api", False):
                usage = self.model._last_native_usage
                if len(usage) != len(states):
                    raise RuntimeError("Native usage counts differ from the patient batch.")
                context["native_usage"] = usage
                if not hasattr(self, "batch_usage"):
                    self.batch_usage = {}
                for counts in usage:
                    for key, value in counts.items():
                        self.batch_usage[key] = self.batch_usage.get(key, 0) + value
            context["seconds"] = time.perf_counter() - started
            self._append(self.calls_path, {**context, "status": "completed", "outputs": outputs})
            for state, output in zip(states, outputs):
                self.event(state, "model_call_completed", agent_id, operation=purpose, call_id=context["call_id"], output=output)
            return outputs
        except Exception as error:
            context.update(error_type=type(error).__name__, error=str(error), out_of_memory=is_oom_error(error),
                           seconds=time.perf_counter() - started)
            error.call_context = self._safe(context)
            try:
                self._append(self.calls_path, {**context, "status": "failed"})
                for state in states:
                    self.event(state, "model_call_failed", **context)
            except Exception as logging_error:
                print(f"Could not finish failure logging: {logging_error}", file=sys.stderr)
            raise


    def _read(self, state, agent_id, modalities):
        private = state["agents"][agent_id]
        views = []
        for modality in modalities:
            permission = self.agents[agent_id]["data_access"][modality]
            view = get_modality_view(state["patient"], modality, permission)
            private["views"][modality] = view
            if view["image"] is not None:
                self.image_refs[id(view["image"])] = {"source_path": view["access"]["source_path"], "size": list(view["image"].size)}
            views.append(self._safe(view))
        private["context_version"] += 1
        return {"views": views}


    def _missingness(self, state, agent_id):
        patient = state["patient"]
        available = patient.get("source_available_modalities", patient["available_modalities"])
        table = patient.get("ehr_data")
        known = table is not None or "ehr" not in available
        recorded = None
        if table is not None:
            missing = {"", "nan", "none", "null", "n/a"}
            recorded = [name for index, name in enumerate(table["variables"])
                        if any(row["values"][index].strip().casefold() not in missing for row in table["rows"])]
        if "ehr" not in available:
            recorded = []
        result = {"available_modalities": [MODALITY_NAMES[key] for key in available],
                  "missing_modalities": [MODALITY_NAMES[key] for key in MODALITIES if key not in available],
                  "ehr_variable_catalog": list(EHR_VARIABLES), "ehr_total_catalog_variables": len(EHR_VARIABLES),
                  "ehr_measurement_missingness_known": known, "ehr_recorded_measurements": recorded,
                  "ehr_measurements_not_recorded": [name for name in EHR_VARIABLES if name.casefold() not in {value.casefold() for value in (recorded or [])}] if known else None}
        if "ehr" in self.agents[agent_id]["data_access"]:
            view = get_modality_view(patient, "ehr", self.agents[agent_id]["data_access"]["ehr"])
            result["your_ehr_view"] = {key: view["access"][key] for key in ("requested_variables", "variables_with_observations", "missing_variables", "time")}
        return result



# The new method has a separate checkpoint protocol and no learned processors.
import random as _vector_random
import torch
from torch import nn
import torch.nn.functional as F
from data.data_utils import LABEL_KEYS, PROBABILITY_KEYS

VECTOR_PROTOCOL = "recipient_query_vectors_v1"


def vector_signature(card):
    """Identify the numerical design independently of names and learning rate."""
    value = {k: v for k, v in card.items() if k not in {"name", "description", "training", "provenance"}}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_vector_card(card, args):
    """Reject unresolved choices or extra learned mechanisms in the new method."""
    card = deepcopy(card)
    check_fields(card, {"schema_version", "name", "description", "execution_mode", "agents", "vectors", "training", "provenance"}, "vector card", {"name", "agents", "vectors"})
    if card.get("schema_version") != 4 or card.get("execution_mode") != "communication_vectors":
        raise ValueError("Use schema_version 4 and execution_mode communication_vectors.")
    if not isinstance(card["agents"], list) or not card["agents"]:
        raise ValueError("Provide at least one vector agent.")
    ids = []
    for agent in card["agents"]:
        check_fields(agent, {"id", "data_access", "tools"}, "vector agent", {"id", "data_access"})
        name = nonempty_text(agent["id"], "agent id")
        if not name.isidentifier() or name in ids:
            raise ValueError("Agent IDs must be unique identifiers.")
        ids.append(name)
        if not agent["data_access"] or set(agent["data_access"]) - set(args.modalities):
            raise ValueError("Agent data access must use enabled modalities.")
        if any(p != "all" for p in agent["data_access"].values()):
            raise ValueError("This protocol uses complete permitted modalities without masks.")
        agent["tools"] = ["predict"]
    config = card["vectors"]
    check_fields(config, {"hops", "self_connections", "peer_connections", "shared_outgoing", "initialization", "initialization_seed", "loss_reduction"}, "vectors", {"hops", "self_connections", "peer_connections", "shared_outgoing", "initialization", "initialization_seed", "loss_reduction"})
    if type(config["hops"]) is not int or config["hops"] not in {1, 3}:
        raise ValueError("Use the agreed 1 or 3 communication hops.")
    if any(type(config[k]) is not bool for k in ("self_connections", "peer_connections", "shared_outgoing")):
        raise ValueError("Connection switches must be boolean.")
    if not config["self_connections"] and (not config["peer_connections"] or len(ids) < 2):
        raise ValueError("At least one connection is required.")
    if config["initialization"] is None:
        config["initialization"] = getattr(args, "query_initialization", None)
    elif getattr(args, "query_initialization", None) not in {None, config["initialization"]}:
        raise ValueError("CLI and card query initialization disagree.")
    if config["initialization"] not in {"distinct_token_embeddings", "gaussian_0.02"}:
        raise ValueError("Query initialization remains unresolved. Set it explicitly after choosing a method.")
    if config["initialization_seed"] is None:
        configured_seed = getattr(args, "query_initialization_seed", None)
        config["initialization_seed"] = args.seed if configured_seed is None else configured_seed
    if type(config["initialization_seed"]) is not int:
        raise ValueError("Initialization seed must be an integer.")
    if config["loss_reduction"] != "mean_agent_full_vocabulary_ce":
        raise ValueError("Use the approved mean of full vocabulary agent losses.")
    if args.load_in_4bit:
        raise ValueError("No quantized backbone adaptation has been approved for this method.")
    if getattr(args, "prepare_latent_cache", False):
        raise ValueError("Communication vectors process raw inputs and do not use the legacy feature cache.")
    return card


class CommunicationVectors(nn.Module):
    """One learned query per directed connection, including self connections."""
    def __init__(self, bridge, ids, config):
        super().__init__()
        self.connection_index, self.keys = {}, []
        for sender in ids:
            for target in ids:
                if sender == target and not config["self_connections"]:
                    continue
                if sender != target and not config["peer_connections"]:
                    continue
                # The approved shared ablation uses ONE query for self and peers.
                key = (sender, "all") if config["shared_outgoing"] else (sender, target)
                if key not in self.keys:
                    self.keys.append(key)
                self.connection_index[(sender, target)] = self.keys.index(key)
        if config["initialization"] == "gaussian_0.02":
            generator = torch.Generator(device=bridge.device).manual_seed(config["initialization_seed"])
            self.initial_token_ids = []
            self.queries = nn.Parameter(torch.randn((len(self.keys), bridge.width), device=bridge.device,
                generator=generator, dtype=torch.float32) * 0.02)
            return
        excluded = set(bridge.tokenizer.all_special_ids)
        order = list(range(min(len(bridge.tokenizer), len(bridge.embedding.weight))))
        rng = _vector_random.Random(config["initialization_seed"])
        rng.shuffle(order)
        candidates = []
        for index in order:
            if index in excluded:
                continue
            text = bridge.tokenizer.decode([index], skip_special_tokens=False)
            if text.strip() and text.isprintable() and "\ufffd" not in text:
                candidates.append(index)
                if len(candidates) == len(self.keys):
                    break
        if len(candidates) < len(self.keys):
            raise ValueError("Not enough ordinary tokens to initialize distinct queries.")
        self.initial_token_ids = candidates
        # Call the embedding module, preserving native embedding scale.
        values = bridge.embed_tokens(self.initial_token_ids).detach().float()
        self.queries = nn.Parameter(values.clone())


COMMUNICATE_FINDINGS = (
    "Assess the clinical question using only the supplied evidence. "
    "Communicate the most relevant clinical findings and uncertainty for the task. "
    "Do not invent findings."
)


class VectorArchitecture:
    """Exchange query readouts and self states through frozen modality agents."""
    def __init__(self, args, model, processor, system_card, bridge=None):
        from backbones import ContinuousBackbone
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_vector_card(system_card, args)
        self.config = self.system_card["vectors"]
        self.agents = self.system_card["agents"]
        self.ids = [a["id"] for a in self.agents]
        self.bridge = bridge or ContinuousBackbone(model, processor, args)
        self.blocks = CommunicationVectors(self.bridge, self.ids, self.config)
        self.training = False
        self.checkpoint_metadata = None
        if args.mode == "inference" and getattr(args, "latent_checkpoint", None):
            from training import read_vector_checkpoint
            saved = read_vector_checkpoint(args.latent_checkpoint)
            if saved["card_signature"] != vector_signature(self.system_card):
                raise ValueError("Vector checkpoint card differs from this architecture.")
            if saved["backbone"] != self.bridge.provenance() or saved["task"] != args.task:
                raise ValueError("Vector checkpoint backbone, software or task differs.")
            self.blocks.load_state_dict(saved["blocks"], strict=True)
            self.blocks.initial_token_ids = saved["initial_token_ids"]
            self.checkpoint_metadata = saved["metadata"]

    def train(self, mode=True):
        """Train queries while keeping the frozen backbone deterministic."""
        self.training = bool(mode)
        self.model.eval()
        self.blocks.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def _prompt(self, patient, agent, round_index, messages, row):
        """Communicate relevant findings on rounds < hops; predict Yes/No on the final round."""
        name, question = agent["id"], task_question(self.args.task, self.args, patient)
        is_final = round_index == self.config["hops"]
        parts = [f"Task: {question}\nYour agent ID: {name}\n"]
        if self.args.task in {"aki", "sepsis"}:
            if "prediction_hour" not in patient:
                raise ValueError("Hourly tasks require an explicit prediction hour.")
            parts.append(f"Prediction hour: {patient['prediction_hour']}\n")
        content, slots = [], {}
        if round_index == 0:
            for mod, permission in agent["data_access"].items():
                view = get_modality_view(patient, mod, permission)
                parts.append(f"\n{MODALITY_NAMES[mod]}:\n")
                if mod == "cxr":
                    if view["image"] is not None:
                        content.append({"type": "image", "image": view["image"]})
                        parts.append("Image attached.\n")
                    else:
                        parts.append("Not available.\n")
                else:
                    parts.append((view["text"] if view["available"] else "Not available.") + "\n")
        else:
            if (name, name) in messages:
                marker = f"[[CV_SELF_{name}]]"
                parts.append(f"\nYour private memory:\n{marker}\n")
                slots[marker] = messages[(name, name)][row:row+1]
            for sender in self.ids:
                if sender == name or (sender, name) not in messages:
                    continue
                marker = f"[[CV_IN_{sender}_TO_{name}]]"
                parts.append(f"\nMessage from {sender}:\n{marker}\n")
                slots[marker] = messages[(sender, name)][row:row+1]
        queries = {}
        if not is_final:
            parts.append(f"\n{COMMUNICATE_FINDINGS}\n")
            for index, (sender, target) in enumerate(self.blocks.keys):
                if sender != name:
                    continue
                marker = f"[[CV_QUERY_{name}_{target}]]"
                parts.append(f"\nReadout addressed to {target}:\n{marker}\n")
                slots[marker] = self.blocks.queries[index:index+1]
                queries[index] = marker
        else:
            parts.append(f"\n{question}\nAnswer only using one word - Yes or No\nAnswer:")
        content.append({"type": "text", "text": "".join(parts)})
        prompt = [{"role": "system", "content": [{"type": "text", "text": "You are a clinical reasoning agent. Use the supplied evidence and messages. Do not invent findings."}]}, {"role": "user", "content": content}]
        return prompt, slots, queries

    def forward_batch(self, batch, record=True):
        """Run initial encoding plus exactly hops receive and process rounds."""
        if not batch:
            raise ValueError("Cannot execute an empty patient batch.")
        clean = [{k: v for k, v in p.items() if k not in {"labels", "label", "ground_truth"}} for p in batch]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        messages, traces, logits = {}, [[] for _ in clean], []
        for round_index in range(self.config["hops"] + 1):
            is_final = round_index == self.config["hops"]
            next_states, logits = {}, []
            for agent in self.agents:
                built = [self._prompt(p, agent, round_index, messages, i) for i, p in enumerate(clean)]
                result = self.bridge.forward([p[0] for p in built], [p[1] for p in built])
                if is_final:
                    logits.append(result["answer_logits"])
                else:
                    for index, marker in built[0][2].items():
                        next_states[index] = torch.cat([q[marker] for q in result["query_states"]], dim=0)
                for i in range(len(clean)):
                    traces[i].append({"kind": "vector_agent_pass", "agent_id": agent["id"], "round": round_index,
                        "raw_modalities": list(agent["data_access"]) if round_index == 0 else [],
                        "received_self": round_index > 0 and (agent["id"], agent["id"]) in messages,
                        "received_peers": [s for s in self.ids if s != agent["id"] and (s, agent["id"]) in messages] if round_index else [],
                        **result["counts"][i]})
            if not is_final:
                messages = {edge: next_states[index] for edge, index in self.blocks.connection_index.items()}
        # Every vocabulary token, including EOS, remains in the training loss.
        full_logits = torch.stack(logits, dim=1)
        binary = full_logits[..., [self.bridge.no_id, self.bridge.yes_id]].float().softmax(-1)
        probabilities = binary[..., 1].mean(dim=1)
        if not torch.isfinite(full_logits).all() or not torch.isfinite(probabilities).all():
            raise RuntimeError("Nonfinite communication vector output.")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        rows = []
        if record:
            for i, patient in enumerate(clean):
                values = {name: float(binary[i,j,1].detach()) for j, name in enumerate(self.ids)}
                risk = math.fsum(values.values()) / len(values)
                rows.append({"stay_id": str(patient["stay_id"]), "subject_id": patient.get("subject_id"),
                    **({"sample_id": str(patient["sample_id"]), "prediction_hour": patient["prediction_hour"]} if "sample_id" in patient else {}),
                    "task": self.args.task, "predictions": {LABEL_KEYS[self.args.task]: int(risk >= .5), PROBABILITY_KEYS[self.args.task]: risk},
                    "prediction_available": True, "prediction_failure": None, "agent_probabilities": values,
                    "predictor_ids": self.ids, "aggregation": "mean", "predictor_weights": {n: 1/len(self.ids) for n in self.ids},
                    "protocol": VECTOR_PROTOCOL, "execution_mode": "communication_vectors", "traces": traces[i],
                    "available_modalities": patient["available_modalities"], "complete_case": patient["complete_case"],
                    "active_inference_seconds_batch": elapsed, "batch_examples": len(clean), "generated_text_tokens": 0,
                    "trainable_parameters": self.blocks.queries.numel(), "communication_hops": self.config["hops"]})
        usage = {"generated_text_tokens": 0,
                 "generated_positions": 0,
                 "latent_positions": sum(t["continuous_positions"] for trace in traces for t in trace),
                 "input_positions": sum(t["input_tokens"] for trace in traces for t in trace),
                 "query_positions": len(clean) * len(self.blocks.keys) * self.config["hops"],
                 "peer_message_positions": len(clean) * self.config["hops"] * sum(a != b for a, b in self.blocks.connection_index),
                 "self_message_positions": len(clean) * self.config["hops"] * sum(a == b for a, b in self.blocks.connection_index)}
        self.last_batch_usage, self.last_batch_seconds = usage, elapsed
        return {"full_logits": full_logits, "probabilities": probabilities, "results": rows, "seconds": elapsed, "usage": usage}

    def predict_batch(self, batch):
        """Expose the shared evaluation interface without changing the method."""
        return self.forward_batch(batch)["results"]

    def answer_loss(self, output, targets):
        """Equal mean of full vocabulary CE over patients and final agents."""
        logits = output["full_logits"]
        targets = targets.to(device=logits.device, dtype=torch.long)
        token_ids = torch.where(targets == 1, self.bridge.yes_id, self.bridge.no_id)
        return F.cross_entropy(logits.float().flatten(0, 1), token_ids[:, None].expand(-1, len(self.ids)).flatten())


def validate_text_communication_card(card, args):
    card = resolve_card_layout(card, args)
    allowed = {"schema_version", "name", "description", "execution_mode", "agents", "hops",
               "self_connections", "peer_connections", "max_new_tokens", "aggregation", "provenance"}
    check_fields(card, allowed, "text communication card", {"name", "agents", "hops"})
    if card.get("schema_version") != 6 or card.get("execution_mode") != "text_communication":
        raise ValueError("Use schema_version 6 and execution_mode text_communication.")
    if card.get("aggregation", "mean") != "mean":
        raise ValueError("Aggregation must be mean across predictors.")
    hops = card["hops"]
    if isinstance(hops, bool) or not isinstance(hops, int) or hops < 1:
        raise ValueError("hops must be a positive integer.")
    max_new_tokens = card.setdefault("max_new_tokens", 192)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer.")
    self_conn = card.setdefault("self_connections", True)
    peer_conn = card.setdefault("peer_connections", True)
    if not isinstance(self_conn, bool) or not isinstance(peer_conn, bool) or (not self_conn and not peer_conn):
        raise ValueError("Enable at least one of self_connections or peer_connections.")
    agents = card["agents"]
    if not isinstance(agents, list) or not agents:
        raise ValueError("agents must be a nonempty list.")
    seen = set()
    for agent in agents:
        check_fields(agent, {"id", "data_access", "tools"}, "agent", {"id", "data_access", "tools"})
        aid = nonempty_text(agent["id"], "agent ID")
        if aid in seen:
            raise ValueError(f"Duplicate agent ID: {aid}")
        seen.add(aid)
        if agent["tools"] != ["predict"]:
            raise ValueError("Text communication agents use tools=['predict'].")
        for mod, perm in agent["data_access"].items():
            if mod not in args.modalities or perm != "all":
                raise ValueError(f"Invalid modality access for {aid}: {mod}")
    return card


class TextCommunicationArchitecture:
    """1-hop (or multi-hop) direct text communication matched to VectorArchitecture."""
    def __init__(self, args, model, processor, system_card, bridge=None):
        from backbones import ContinuousBackbone
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_text_communication_card(system_card, args)
        self.agents = self.system_card["agents"]
        self.ids = [a["id"] for a in self.agents]
        self.hops = self.system_card["hops"]
        self.self_connections = self.system_card["self_connections"]
        self.peer_connections = self.system_card["peer_connections"]
        self.max_new_tokens = self.system_card["max_new_tokens"]
        self.bridge = bridge or ContinuousBackbone(model, processor, args)
        self.training = False

    def train(self, mode=True):
        self.training = False
        self.model.eval()
        return self

    def eval(self):
        return self.train(False)

    def _prompt(self, patient, agent, round_index, messages, row):
        name, question = agent["id"], task_question(self.args.task, self.args, patient)
        is_final = round_index == self.hops
        parts = [f"Task: {question}\nYour agent ID: {name}\n"]
        if self.args.task in {"aki", "sepsis"}:
            if "prediction_hour" not in patient:
                raise ValueError("Hourly tasks require an explicit prediction hour.")
            parts.append(f"Prediction hour: {patient['prediction_hour']}\n")
        content = []
        if round_index == 0:
            for mod, permission in agent["data_access"].items():
                view = get_modality_view(patient, mod, permission)
                parts.append(f"\n{MODALITY_NAMES[mod]}:\n")
                if mod == "cxr":
                    if view["image"] is not None:
                        content.append({"type": "image", "image": view["image"]})
                        parts.append("Image attached.\n")
                    else:
                        parts.append("Not available.\n")
                else:
                    parts.append((view["text"] if view["available"] else "Not available.") + "\n")
        else:
            if self.self_connections and name in messages:
                parts.append(f"\nYour private memory:\n{messages[name][row]}\n")
            if self.peer_connections:
                for sender in self.ids:
                    if sender == name or sender not in messages:
                        continue
                    parts.append(f"\nMessage from {sender}:\n{messages[sender][row]}\n")
        if not is_final:
            parts.append(f"\n{COMMUNICATE_FINDINGS}\nReturn a concise clinical summary only.\nSummary:")
        else:
            parts.append(f"\n{question}\nAnswer only using one word - Yes or No\nAnswer:")
        content.append({"type": "text", "text": "".join(parts)})
        return [{"role": "system", "content": [{"type": "text", "text": "You are a clinical reasoning agent. Use the supplied evidence and messages. Do not invent findings."}]},
                {"role": "user", "content": content}]

    def predict_batch(self, batch):
        if not batch:
            raise ValueError("Cannot execute an empty patient batch.")
        clean = [{k: v for k, v in p.items() if k not in {"labels", "label", "ground_truth"}} for p in batch]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        messages, traces, logits = {}, [[] for _ in clean], []
        usage = {"input_positions": 0, "generated_positions": 0, "generated_text_tokens": 0,
                 "latent_positions": 0, "input_images": 0}
        for round_index in range(self.hops + 1):
            is_final = round_index == self.hops
            next_messages = {}
            for agent in self.agents:
                aid = agent["id"]
                prompts = [self._prompt(p, agent, round_index, messages, i) for i, p in enumerate(clean)]
                if not is_final:
                    texts = generate_response(prompts, self.model, self.processor,
                                              max_tokens=self.max_new_tokens, do_sample=False)
                    cleaned_texts = [(t or "").strip() or "(no summary generated)" for t in texts]
                    next_messages[aid] = cleaned_texts
                    per_row_usage = getattr(self.model, "_last_native_usage", None) or [{} for _ in clean]
                    for i, row_u in enumerate(per_row_usage):
                        for key in ("input_positions", "generated_positions", "generated_text_tokens", "input_images"):
                            usage[key] += int(row_u.get(key, 0))
                        traces[i].append({"kind": "text_agent_communicate", "agent_id": aid, "round": round_index,
                                          "summary_chars": len(cleaned_texts[i]),
                                          "generated_text_tokens": int(row_u.get("generated_text_tokens", 0))})
                else:
                    with torch.inference_mode():
                        result = self.bridge.forward(prompts, [{} for _ in prompts])
                    logits.append(result["answer_logits"])
                    for i, cnt in enumerate(result["counts"]):
                        usage["input_positions"] += int(cnt.get("input_tokens", 0))
                        usage["input_images"] += int(cnt.get("input_images", 0))
                        traces[i].append({"kind": "text_agent_predict", "agent_id": aid, "round": round_index,
                                          "input_tokens": int(cnt.get("input_tokens", 0))})
            if not is_final:
                messages = next_messages
        full_logits = torch.stack(logits, dim=1)
        binary = full_logits[..., [self.bridge.no_id, self.bridge.yes_id]].float().softmax(-1)
        if not torch.isfinite(full_logits).all():
            raise RuntimeError("Nonfinite TextMAS answer logits.")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        rows = []
        for i, patient in enumerate(clean):
            values = {name: float(binary[i, j, 1].detach()) for j, name in enumerate(self.ids)}
            risk = math.fsum(values.values()) / len(values)
            rows.append({"stay_id": str(patient["stay_id"]), "subject_id": patient.get("subject_id"),
                **({"sample_id": str(patient["sample_id"]), "prediction_hour": patient["prediction_hour"]} if "sample_id" in patient else {}),
                "task": self.args.task, "predictions": {LABEL_KEYS[self.args.task]: int(risk >= .5), PROBABILITY_KEYS[self.args.task]: risk},
                "prediction_available": True, "prediction_failure": None, "agent_probabilities": values,
                "predictor_ids": self.ids, "aggregation": "mean", "predictor_weights": {n: 1 / len(self.ids) for n in self.ids},
                "protocol": "text_communication_v1", "execution_mode": "text_communication", "traces": traces[i],
                "available_modalities": patient["available_modalities"], "complete_case": patient["complete_case"],
                "active_inference_seconds_batch": elapsed, "batch_examples": len(clean),
                "communication_hops": self.hops})
        self.last_batch_usage, self.last_batch_seconds = usage, elapsed
        return rows


# Baseline tools have their own validated card vocabulary. They are not added
# to the text controller's action menu or substituted for proposal operations.



from contextlib import contextmanager, nullcontext
import inspect
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
from backbones import ContinuousBackbone


# Original baseline adapter implementations

IGNORE_TOKEN_ID = IGNORE = -100
EPS = 1e-8


class AdaptiveProjection(nn.Module):
    """Adaptive numerical range projection layer"""

    def __init__(self, hidden_size):
        super().__init__()
        # Learnable scaling factors
        self.scale = nn.Parameter(torch.tensor(0.2))
        self.output_scale = nn.Parameter(torch.tensor(0.1))

        # Dynamic range adaptation layer
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size)
        )
        self._init_weights()

    def _init_weights(self):
        # First layer: small range initialization
        nn.init.normal_(self.proj[0].weight, mean=0, std=0.02)
        nn.init.zeros_(self.proj[0].bias)

        # Second layer: standard initialization
        nn.init.xavier_uniform_(self.proj[3].weight, gain=1e-2)
        nn.init.zeros_(self.proj[3].bias)

    def forward(self, x):
        # Three-step processing pipeline
        residual = x * self.scale  # Preserve original scaled signal
        x = self.proj(residual)  # Feature transformation
        return (residual + x) * self.output_scale


class ModelWithInsertedHiddenState(nn.Module):
    def __init__(self, base_model, prepended_length, hidden_size, prepended_learnable=False, num_heads=8,
                 plan_similarity_weight=0.5, random_contrast_weight=1.5, prepended_input_dim=None):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = hidden_size
        self.step_count = 0
        self.prepended_length = prepended_length
        self.prepended_learnable = prepended_learnable
        self.config = base_model.config
        self.tokenizer = None
        self.ratio_list = []

        self.contrastive_weight = 0.1
        self.plan_similarity_weight = plan_similarity_weight
        self.random_contrast_weight = random_contrast_weight

        self.prepended_input_dim = prepended_input_dim
        if prepended_input_dim is not None and prepended_input_dim != hidden_size:
            self.input_projector = nn.Linear(prepended_input_dim, hidden_size, bias=True)
        else:
            self.input_projector = None

        # MHA layer configuration
        self.hidden_mha = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )

        self._init_mha_weights()

        # Normalization layers
        self.pre_ln = nn.LayerNorm(hidden_size, eps=1e-6)
        self.post_ln = nn.LayerNorm(hidden_size, eps=1e-6)

        # Adaptive projection layer
        self.adaptive_proj = AdaptiveProjection(hidden_size)

        # Learnable scaling factors (obtained from adaptive_proj)
        self.scale = self.adaptive_proj.scale
        self.output_scale = self.adaptive_proj.output_scale

        # Learnable default hidden state if needed (as fallback)
        if prepended_learnable:
            self.default_prepended_hidden_state = nn.Parameter(
                torch.randn(prepended_length, hidden_size) * 0.02
            )
        else:
            self.register_buffer(
                'default_prepended_hidden_state',
                torch.zeros(prepended_length, hidden_size)
            )

    def _init_mha_weights(self):
        """Initialize MHA layer weights"""
        registered_params = self.hidden_mha._parameters.keys()

        for param_name in ['q_proj_weight', 'k_proj_weight', 'v_proj_weight']:
            if param_name in registered_params:
                param = getattr(self.hidden_mha, param_name)
                if param is not None:
                    nn.init.xavier_uniform_(param, gain=1.0 / math.sqrt(3))

        if 'in_proj_weight' in registered_params:
            param = self.hidden_mha._parameters['in_proj_weight']
            if param is not None:
                nn.init.xavier_uniform_(param, gain=1.0 / math.sqrt(3))

        for bias_name in ['q_proj_bias', 'k_proj_bias', 'v_proj_bias', 'in_proj_bias']:
            if bias_name in registered_params:
                param = getattr(self.hidden_mha, bias_name)
                if param is not None:
                    nn.init.constant_(param, 0.)

        if hasattr(self.hidden_mha, 'out_proj'):
            nn.init.xavier_uniform_(self.hidden_mha.out_proj.weight, gain=1.0)
            if self.hidden_mha.out_proj.bias is not None:
                nn.init.constant_(self.hidden_mha.out_proj.bias, 0.)

        # Ensure MHA parameters are trainable
        for name, param in self.hidden_mha.named_parameters():
            if not param.requires_grad:
                param.requires_grad = True

    def process_hidden_states(self, x):
        # Ensure consistent device/dtype with layer parameters and contiguous memory
        dev = self.pre_ln.weight.device
        dtyp = self.pre_ln.weight.dtype
        x = x.to(device=dev, dtype=dtyp, non_blocking=True).contiguous()

        if self.input_projector is not None:
            x = self.input_projector(x)

        normed = self.pre_ln(x).contiguous()

        w_dtype = None
        ipw = getattr(self.hidden_mha, "in_proj_weight", None)
        if isinstance(ipw, torch.Tensor):
            w_dtype = ipw.dtype
        else:
            opw = getattr(getattr(self.hidden_mha, "out_proj", None), "weight", None)
            if isinstance(opw, torch.Tensor):
                w_dtype = opw.dtype
        if w_dtype is None:
            w_dtype = dtyp

        with torch.amp.autocast("cuda", enabled=False):
            q = normed.to(dtype=w_dtype).contiguous()
            k = normed.to(dtype=w_dtype).contiguous()
            v = normed.to(dtype=w_dtype).contiguous()

            attn_out, _ = self.hidden_mha(q, k, v, need_weights=False)

        attn_out = attn_out.to(dtyp)
        out = self.post_ln(normed + attn_out)
        projected = self.adaptive_proj(out)

        self.step_count += 1
        return projected

    def forward(self, input_tensors):
        """Complete forward pass (hidden processing only)"""
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            processed = self.process_hidden_states(input_tensors)
            out = torch.clamp(processed, -10.0, 10.0)
            return out

    def normalize_hidden_to_embedding_distribution(self, hidden_state, reference_embeds):
        ref_mean = reference_embeds.mean()
        ref_std = reference_embeds.std()
        hidden_mean = hidden_state.mean()
        hidden_std = hidden_state.std()
        normalized_hidden = (hidden_state - hidden_mean) / (hidden_std + 1e-8)
        adjusted_hidden = normalized_hidden * ref_std + ref_mean
        return adjusted_hidden

    def adaptive_mix_with_balanced_distribution(self, hidden_state, plan_embeds, mix_ratio):
        hidden_std = hidden_state.std() + 1e-8
        plan_std = plan_embeds.std() + 1e-8
        ratio = hidden_std / plan_std

        if mix_ratio == 0.0:
            result = plan_embeds
        elif mix_ratio == 1.0:
            result = hidden_state
        else:
            plan_len = plan_embeds.size(0)
            hidden_len = hidden_state.size(0)

            hidden_part_len = int(round(hidden_len * mix_ratio))
            plan_part_len = int(round(plan_len * mix_ratio))

            hidden_part = hidden_state[:hidden_part_len]
            plan_part = plan_embeds[plan_part_len:]

            result = torch.cat([hidden_part, plan_part], dim=0)

        return result

    def process_hidden_states_list(self, hidden_states_list):
        processed_list = []
        for hidden_state in hidden_states_list:
            if hidden_state is not None:
                processed = self.process_hidden_states(hidden_state.unsqueeze(0)).squeeze(0)
                processed_list.append(processed)
            else:
                processed_list.append(None)
        return processed_list

    def adjust_weights_dynamically(self, random_contrast_loss, plan_similarity_loss):
        plan_normalized = max(0.0, min(1.0, plan_similarity_loss / 4))
        self.plan_similarity_weight = 0.01 + plan_normalized * 0.04

        contrast_normalized = max(0.0, min(1.0, random_contrast_loss / 0.69))
        self.random_contrast_weight = 0.01 + contrast_normalized * 0.49

    def insert_plan_tokens(self, input_ids, attention_mask, labels, human_end_positions, plans):
        batch_size = input_ids.shape[0]
        new_input_ids = []
        new_attention_mask = []
        new_labels = []

        if isinstance(human_end_positions, torch.Tensor):
            hep_list = human_end_positions.detach().to('cpu', non_blocking=True).tolist()
        else:
            hep_list = human_end_positions

        bop_token_id = self.tokenizer.convert_tokens_to_ids('<bop>')
        eop_token_id = self.tokenizer.convert_tokens_to_ids('<eop>')

        for batch_idx in range(batch_size):
            insert_pos = int(hep_list[batch_idx])
            if insert_pos >= 0 and plans[batch_idx]:
                plan_token_ids = torch.tensor(plans[batch_idx], device=input_ids.device)

                before_ids = input_ids[batch_idx, :insert_pos]
                after_ids = input_ids[batch_idx, insert_pos:]

                bop_tensor = torch.tensor([bop_token_id], device=input_ids.device)
                eop_tensor = torch.tensor([eop_token_id], device=input_ids.device)
                marked_plan_ids = torch.cat([bop_tensor, plan_token_ids, eop_tensor], dim=0)

                new_seq = torch.cat([before_ids, marked_plan_ids, after_ids], dim=0)
                new_input_ids.append(new_seq)

                if attention_mask is not None:
                    before_mask = attention_mask[batch_idx, :insert_pos]
                    after_mask = attention_mask[batch_idx, insert_pos:]
                    plan_mask = torch.ones(len(marked_plan_ids), device=attention_mask.device,
                                           dtype=attention_mask.dtype)
                    new_attention_mask.append(torch.cat([before_mask, plan_mask, after_mask], dim=0))

                if labels is not None:
                    before_labels = labels[batch_idx, :insert_pos]
                    after_labels = labels[batch_idx, insert_pos:]
                    plan_labels = torch.full((len(marked_plan_ids),), IGNORE_TOKEN_ID, device=labels.device,
                                             dtype=labels.dtype)
                    new_labels.append(torch.cat([before_labels, plan_labels, after_labels], dim=0))
            else:
                new_input_ids.append(input_ids[batch_idx])
                if attention_mask is not None:
                    new_attention_mask.append(attention_mask[batch_idx])
                if labels is not None:
                    new_labels.append(labels[batch_idx])

        result = {
            'input_ids': pad_sequence(new_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id),
            'attention_mask': pad_sequence(new_attention_mask, batch_first=True,
                                           padding_value=0) if new_attention_mask else None,
            'labels': pad_sequence(new_labels, batch_first=True, padding_value=IGNORE_TOKEN_ID) if new_labels else None,
        }
        return result

    def cross_gpu_negatives(self, prepended_hidden_states):
        local_pairs = [
            (idx, h.detach().cpu())
            for idx, h in enumerate(prepended_hidden_states)
            if h is not None
        ]
        if not local_pairs:
            return [None] * len(prepended_hidden_states)

        if dist.is_available() and dist.is_initialized():
            local = [h for _, h in local_pairs]
            all_lists = [None] * dist.get_world_size()
            dist.all_gather_object(all_lists, local)
            pool = []
            for lst in all_lists:
                pool.extend(lst)
        else:
            pool = [h for _, h in local_pairs]

        negs = []
        for sample_idx, hidden_state in enumerate(prepended_hidden_states):
            if hidden_state is None:
                negs.append(None)
                continue

            candidates = pool
            if not (dist.is_available() and dist.is_initialized()) and len(local_pairs) > 1:
                candidates = [h for idx, h in local_pairs if idx != sample_idx]

            choice = torch.randint(0, len(candidates), (1,)).item()
            negs.append(candidates[choice].to(hidden_state.device))
        return negs

    def _forward_with_hidden_states_curriculum(
            self, input_ids, plan_ids, attention_mask, inputs_embeds, labels,
            human_end_positions, prepended_hidden_states,
            past_key_values, use_cache, output_attentions,
            output_hidden_states, return_dict,
            mode: str = "normal",
            **kwargs
    ):
        emb_weight = self.base_model.get_input_embeddings().weight
        device = emb_weight.device
        model_dtype = emb_weight.dtype

        disable_mix = bool(kwargs.get("disable_mix", False))

        if isinstance(human_end_positions, torch.Tensor):
            human_end_positions_list = human_end_positions.detach().to('cpu', non_blocking=True).tolist()
        else:
            human_end_positions_list = human_end_positions

        if input_ids is not None and inputs_embeds is None:
            inputs_embeds = self.base_model.get_input_embeddings()(input_ids).to(model_dtype)

        plan_embeds_list = []
        for plan_item in plan_ids:
            plan_tensor = torch.tensor(plan_item, device=device)
            plan_embeds = self.base_model.get_input_embeddings()(plan_tensor).to(model_dtype)
            plan_embeds = plan_embeds.requires_grad_(True)
            plan_embeds_list.append(plan_embeds)

        inputs_embeds = inputs_embeds.to(dtype=model_dtype)

        task_embeds_list = []
        for i, task_item in enumerate(inputs_embeds):
            insert_pos = int(human_end_positions_list[i])
            before = inputs_embeds[i, :insert_pos]
            task_embeds_list.append(before)

        if prepended_hidden_states is not None:
            _aligned = []
            for h in prepended_hidden_states:
                if h is None:
                    _aligned.append(None)
                else:
                    _aligned.append(h.to(device=device, dtype=model_dtype, non_blocking=True))
            prepended_hidden_states = _aligned

            prepended_hidden_states = self.process_hidden_states_list(prepended_hidden_states)
            self._last_processed_hidden_states = prepended_hidden_states

        bop_token_id = self.tokenizer.convert_tokens_to_ids('<bop>')
        eop_token_id = self.tokenizer.convert_tokens_to_ids('<eop>')

        emb_layer = self.base_model.get_input_embeddings()
        emb_weight = emb_layer.weight

        if bop_token_id is None or eop_token_id is None:
            raise RuntimeError(
                "Special tokens <bop>/<eop> not found in tokenizer. "
                "Make sure you added them and resized embeddings before building datasets."
            )

        vocab_size = emb_weight.size(0)
        if not (0 <= bop_token_id < vocab_size) or not (0 <= eop_token_id < vocab_size):
            raise RuntimeError(
                f"Special token id out of range: bop={bop_token_id}, eop={eop_token_id}, vocab={vocab_size}. "
                "Did you call model.resize_token_embeddings(len(tokenizer)) after adding special tokens?"
            )

        bop_vec = emb_weight[bop_token_id].to(dtype=model_dtype)
        eop_vec = emb_weight[eop_token_id].to(dtype=model_dtype)

        batch_size = inputs_embeds.shape[0]
        new_inputs_embeds = []
        new_attention_mask = [] if attention_mask is not None else None
        new_labels = [] if labels is not None else None

        for batch_idx in range(batch_size):
            insert_pos = int(human_end_positions_list[batch_idx])
            if insert_pos < 0:
                new_inputs_embeds.append(inputs_embeds[batch_idx])
                if attention_mask is not None:
                    new_attention_mask.append(attention_mask[batch_idx])
                if labels is not None:
                    new_labels.append(labels[batch_idx])
                continue

            before = inputs_embeds[batch_idx, :insert_pos]
            after = inputs_embeds[batch_idx, insert_pos:]

            if prepended_hidden_states is not None and batch_idx < len(prepended_hidden_states):
                hidden_state_to_use = prepended_hidden_states[batch_idx]
            else:
                hidden_state_to_use = None

            plan_embeds = plan_embeds_list[batch_idx]

            if disable_mix or hidden_state_to_use is None:
                mixed_hidden_state = hidden_state_to_use
            else:
                random_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

                if len(self.ratio_list) <= batch_idx:
                    mix_ratio = random.choice(random_list)
                    self.ratio_list.append(mix_ratio)
                else:
                    mix_ratio = self.ratio_list[batch_idx]

                mixed_hidden_state = self.adaptive_mix_with_balanced_distribution(
                    hidden_state_to_use, plan_embeds, mix_ratio
                )

            if mixed_hidden_state is None:
                marked_hidden_state = torch.cat([
                    bop_vec.unsqueeze(0),
                    eop_vec.unsqueeze(0)
                ], dim=0).to(dtype=model_dtype)
            else:
                marked_hidden_state = torch.cat([
                    bop_vec.unsqueeze(0),
                    mixed_hidden_state,
                    eop_vec.unsqueeze(0)
                ], dim=0).to(dtype=model_dtype)

            batch_embeds = torch.cat([before, marked_hidden_state, after], dim=0)
            new_inputs_embeds.append(batch_embeds)

            if attention_mask is not None:
                before_mask = attention_mask[batch_idx, :insert_pos]
                after_mask = attention_mask[batch_idx, insert_pos:]
                prepended_mask = torch.ones(
                    marked_hidden_state.size(0),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device
                )
                batch_mask = torch.cat([before_mask, prepended_mask, after_mask], dim=0)
                new_attention_mask.append(batch_mask)

            if labels is not None:
                before_labels = labels[batch_idx, :insert_pos]
                after_labels = labels[batch_idx, insert_pos:]
                prepended_labels = torch.full(
                    (marked_hidden_state.size(0),),
                    IGNORE_TOKEN_ID,
                    dtype=labels.dtype,
                    device=labels.device
                )
                batch_labels = torch.cat([before_labels, prepended_labels, after_labels], dim=0)
                new_labels.append(batch_labels)

        inputs_embeds = torch.nn.utils.rnn.pad_sequence(new_inputs_embeds, batch_first=True, padding_value=0)
        if new_attention_mask:
            attention_mask = torch.nn.utils.rnn.pad_sequence(new_attention_mask, batch_first=True, padding_value=0)
        if new_labels:
            labels = torch.nn.utils.rnn.pad_sequence(new_labels, batch_first=True, padding_value=IGNORE_TOKEN_ID)

        if attention_mask is not None:
            attention_mask = attention_mask.to(device=inputs_embeds.device, dtype=torch.float32,
                                               non_blocking=True).contiguous()

        outputs = self.base_model(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs
        )

        return outputs, attention_mask, labels

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            plans=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            human_end_positions=None,
            prepended_hidden_states=None,
            fuse_delta=True,
            **kwargs
    ):
        emb_weight = self.base_model.get_input_embeddings().weight
        device = emb_weight.device
        model_dtype = emb_weight.dtype

        self._current_batch_hidden_states = prepended_hidden_states

        if input_ids is not None:
            input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        if inputs_embeds is not None:
            inputs_embeds = inputs_embeds.to(device)
        if labels is not None:
            labels = labels.to(device)

        if input_ids is not None:
            batch_size, seq_len = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_len, hidden_size = inputs_embeds.shape
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        hidden_state_seq_len = []
        plan_seq_len = []
        for item in prepended_hidden_states:
            hidden_state_seq_len.append(item.shape[0])

        prepende_hidden_states_store = prepended_hidden_states

        for item in plans:
            plan_seq_len.append(len(item))

        # Plan text insertion
        plan_outputs = None
        attention_mask_p = None
        labels_p = None
        if plans is not None:
            with torch.no_grad():
                plan_data = self.insert_plan_tokens(
                    input_ids, attention_mask, labels, human_end_positions, plans
                )
                plan_outputs = self.base_model(
                    input_ids=plan_data['input_ids'],
                    attention_mask=plan_data['attention_mask'],
                    labels=plan_data['labels'],
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    **kwargs
                )

                attention_mask_p = plan_data['attention_mask']
                labels_p = plan_data['labels']

        random_outputs = None
        negs = self.cross_gpu_negatives(prepended_hidden_states)
        random_hidden_states = negs

        for i in range(len(random_hidden_states)):
            if random_hidden_states[i] is None or prepended_hidden_states[i] is None:
                continue
            hidden_state_len = prepended_hidden_states[i].size(0)
            if random_hidden_states[i].size(0) >= hidden_state_len:
                random_hidden_states[i] = random_hidden_states[i][:hidden_state_len]
            else:
                repeat_times = (hidden_state_len // random_hidden_states[i].shape[0]) + 1
                repeated = random_hidden_states[i].repeat(repeat_times, 1)[:hidden_state_len]
                noise = torch.randn_like(repeated) * 0.01
                random_hidden_states[i] = repeated + noise

        with torch.no_grad():
            random_outputs, attention_mask_r, labels_r = self._forward_with_hidden_states_curriculum(
                input_ids, plans, attention_mask, inputs_embeds, labels,
                human_end_positions, random_hidden_states,
                past_key_values, use_cache, output_attentions,
                output_hidden_states, return_dict,
                mode="random",
                **kwargs
            )

        self.ratio_list = []
        normal_outputs, attention_mask_n, labels_n = self._forward_with_hidden_states_curriculum(
            input_ids, plans, attention_mask, inputs_embeds, labels,
            human_end_positions, prepended_hidden_states,
            past_key_values, use_cache, output_attentions,
            output_hidden_states, return_dict,
            mode="normal",
            **kwargs
        )

        # Calculate KL/JSD loss
        if plan_outputs is not None and human_end_positions is not None:
            ce_loss_only = normal_outputs.loss.detach()

            plan_similarity_loss = self.calculate_plan_similarity_loss(
                normal_outputs.logits, plan_outputs.logits,
                attention_mask_n, attention_mask_p, labels_n, labels_p
            )

            random_contrast_loss = self.calculate_random_contrast_loss(
                normal_outputs.logits, random_outputs.logits,
                attention_mask_n, attention_mask_r, labels_n, labels_r
            )

            self.adjust_weights_dynamically(random_contrast_loss, plan_similarity_loss)

            total_loss = normal_outputs.loss \
                         + self.plan_similarity_weight * plan_similarity_loss \
                         + self.random_contrast_weight * random_contrast_loss

            self._current_loss = total_loss

            if not self.training:
                self.last_loss_components = {
                    "eval_ce_loss": float(ce_loss_only.item()),
                    "eval_plan_similarity": float(plan_similarity_loss.detach().item()),
                    "eval_random_contrast": float(random_contrast_loss.detach().item()),
                    "eval_total_loss": float(total_loss.detach().item()),
                    "plan_w": float(self.plan_similarity_weight),
                    "random_w": float(self.random_contrast_weight),
                }

            normal_outputs.loss = total_loss

        return normal_outputs

    def _first_supervised_pos(self, labels, attn):
        mask = (
                (labels != IGNORE) &
                (labels != 151644) &
                (labels != 151645) &
                (labels != 198) &
                attn.bool()
        )
        pos = mask.nonzero(as_tuple=False)
        return pos[0, 0].item() if len(pos) else None

    def _avg_ce_masked(self, logits, labels, attn_mask):
        if logits is None:
            return None
        mask = (labels.ne(IGNORE) & attn_mask.bool())
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits.device)
        logit_sel = logits[mask]
        y_sel = labels[mask].long()
        return F.cross_entropy(logit_sel, y_sel, reduction="mean")

    def _js_bits_masked(self, logits_p, logits_q, labels, attn_mask):
        mask = (labels.ne(IGNORE) & attn_mask.bool())
        if mask.sum() == 0:
            return torch.tensor(0.0, device=logits_p.device)
        p = F.softmax(logits_p[mask], dim=-1).clamp_min(EPS)
        q = F.softmax(logits_q[mask], dim=-1).clamp_min(EPS)
        m = 0.5 * (p + q)
        js_nats = 0.5 * F.kl_div(p.log(), m, reduction="batchmean") + \
                  0.5 * F.kl_div(q.log(), m, reduction="batchmean")
        return js_nats / math.log(2)

    def calculate_plan_similarity_loss(
            self,
            normal_logits, plan_logits,
            attention_mask_n, attention_mask_p,
            labels_n, labels_p,
            margin_kl=0.7, margin_cos=0.3,
    ):
        losses = []
        B = normal_logits.size(0)

        for i in range(B):
            s_n = self._first_supervised_pos(labels_n[i], attention_mask_n[i])
            s_p = self._first_supervised_pos(labels_p[i], attention_mask_p[i])
            if s_n is None or s_p is None:
                continue

            max_len = min(normal_logits.size(1) - s_n,
                          plan_logits.size(1) - s_p)
            n_slice = normal_logits[i, s_n: s_n + max_len]
            p_slice = plan_logits[i, s_p: s_p + max_len].detach()

            joint = (attention_mask_n[i, s_n: s_n + max_len].bool() &
                     attention_mask_p[i, s_p: s_p + max_len].bool() &
                     labels_n[i, s_n: s_n + max_len].ne(IGNORE) &
                     labels_p[i, s_p: s_p + max_len].ne(IGNORE))
            if not joint.any():
                continue

            n_logits = n_slice[joint].float()
            p_logits = p_slice[joint].float()

            kl = F.kl_div(F.log_softmax(n_logits, dim=-1),
                          F.softmax(p_logits, dim=-1).clamp_min(EPS),
                          reduction="batchmean")
            n_prob = F.softmax(n_logits, dim=-1).clamp_min(EPS).view(-1)
            p_prob = F.softmax(p_logits, dim=-1).clamp_min(EPS).view(-1)
            cos_loss = 1.0 - F.cosine_similarity(n_prob, p_prob, dim=0)

            cur_loss = margin_kl * kl + margin_cos * cos_loss
            losses.append(cur_loss)

        final = torch.stack(losses).mean() if losses else \
            torch.tensor(0.0, device=normal_logits.device, requires_grad=True)

        return final

    def calculate_random_contrast_loss(
            self,
            normal_logits, random_logits,
            attention_mask_n, attention_mask_r,
            labels_n, labels_r,
            margin=0.69,
    ):
        def js(p, q):
            # True bounded symmetric JS divergence: 0.5 * KL(p || m) + 0.5 * KL(q || m).
            # F.kl_div(log_target_dist, source_dist) avoids the exploding -m/p gradient of KL(m || p).
            m = (0.5 * (p + q)).clamp_min(EPS)
            return 0.5 * F.kl_div(m.log(), p, reduction='batchmean') + \
                0.5 * F.kl_div(m.log(), q, reduction='batchmean')

        losses = []
        B = normal_logits.size(0)

        for i in range(B):
            s = self._first_supervised_pos(labels_n[i], attention_mask_n[i])
            if s is None:
                continue

            max_len = min(normal_logits.size(1) - s,
                          random_logits.size(1) - s)
            n_slice = normal_logits[i, s: s + max_len]
            r_slice = random_logits[i, s: s + max_len].detach()

            joint = (attention_mask_n[i, s: s + max_len].bool() &
                     attention_mask_r[i, s: s + max_len].bool() &
                     labels_n[i, s: s + max_len].ne(IGNORE) &
                     labels_r[i, s: s + max_len].ne(IGNORE))
            if not joint.any():
                continue

            n_probs = F.softmax(n_slice[joint].float(), dim=-1).clamp_min(EPS)
            r_probs = F.softmax(r_slice[joint].float(), dim=-1).clamp_min(EPS)

            loss = torch.clamp(margin - js(n_probs, r_probs), min=0.0)
            losses.append(loss)

        final = torch.stack(losses).mean() if losses else \
            torch.tensor(0.0, device=normal_logits.device, requires_grad=True)

        return final

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.base_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.base_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.base_model.set_output_embeddings(new_embeddings)

    def resize_token_embeddings(self, new_num_tokens, **kwargs):
        kwargs.setdefault("mean_resizing", False)
        return self.base_model.resize_token_embeddings(new_num_tokens, **kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)

    def save_pretrained(self, save_directory, **kwargs):
        import os, json
        import numpy as np
        os.makedirs(save_directory, exist_ok=True)

        self.base_model.save_pretrained(save_directory, **kwargs)

        if getattr(self, "prepended_learnable", False):
            prepended_state_path = os.path.join(save_directory, "default_prepended_hidden_state.pt")
            torch.save(self.default_prepended_hidden_state, prepended_state_path)

        mha_state_path = os.path.join(save_directory, "hidden_mha_state.pt")
        mha_state = {
            "hidden_mha": self.hidden_mha.state_dict(),
            "pre_ln": self.pre_ln.state_dict(),
            "post_ln": self.post_ln.state_dict(),
            "adaptive_proj": self.adaptive_proj.state_dict(),
            "scale": float(self.scale.detach().cpu().item()) if hasattr(self.scale, "item") else float(self.scale),
            "output_scale": float(self.output_scale.detach().cpu().item()) if hasattr(self.output_scale, "item") else float(self.output_scale),
        }
        torch.save(mha_state, mha_state_path)

        def _to_py(v):
            try:
                if isinstance(v, (bool, int, float, str)) or v is None:
                    return v
                if hasattr(v, "item"):
                    return v.item()
                if isinstance(v, (np.integer,)):
                    return int(v)
                if isinstance(v, (np.floating,)):
                    return float(v)
                if isinstance(v, (np.bool_,)):
                    return bool(v)
            except Exception:
                pass
            return str(v)

        if hasattr(self, "default_prepended_hidden_state"):
            hidden_size_val = int(self.default_prepended_hidden_state.shape[-1])
        else:
            hidden_size_val = int(getattr(self.base_model.config, "hidden_size", getattr(self, "hidden_size", 0)))

        prepended_config = {
            "prepended_length": _to_py(getattr(self, "prepended_length", 0)),
            "prepended_learnable": _to_py(getattr(self, "prepended_learnable", False)),
            "hidden_size": _to_py(hidden_size_val),
            "mha_num_heads": _to_py(getattr(self.hidden_mha, "num_heads", 0)),
            "plan_similarity_weight": _to_py(getattr(self, "plan_similarity_weight", 0.0)),
            "random_contrast_weight": _to_py(getattr(self, "random_contrast_weight", 0.0)),
        }

        config_path = os.path.join(save_directory, "prepended_config.json")
        with open(config_path, "w") as f:
            json.dump(prepended_config, f, indent=2)


INNER_ADAPTER_ALIASES = {
    "1layer": "linear_adapter",
    "1layer_res": "linear_res_adapter",
    "2layer": "adapter",
    "2layer_res": "res_adapter",
    "2layer_ln_res": "ln_res_adapter",
}


INNER_ADAPTER_TYPES = {
    "linear_adapter",
    "linear_res_adapter",
    "adapter",
    "res_adapter",
    "ln_res_adapter",
}


OUTER_ADAPTER_ALIASES = {
    "1layer": "outer_linear_adapter",
    "1layer_res": "outer_linear_res_adapter",
    "2layer": "outer_adapter",
    "2layer_res": "outer_res_adapter",
    "2layer_ln_res": "outer_ln_res_adapter",
}


OUTER_ADAPTER_TYPES = {
    "outer_linear_adapter",
    "outer_linear_res_adapter",
    "outer_adapter",
    "outer_res_adapter",
    "outer_ln_adapter",
    "outer_ln_res_adapter",
}


def normalize_inner_adapter_type(adapter_type: str) -> str:
    adapter_type = INNER_ADAPTER_ALIASES.get(adapter_type, adapter_type)
    if adapter_type not in INNER_ADAPTER_TYPES:
        raise ValueError(f"Unsupported adapter_type: {adapter_type}")
    return adapter_type


def normalize_outer_adapter_type(adapter_type: str) -> str:
    adapter_type = OUTER_ADAPTER_ALIASES.get(adapter_type, adapter_type)
    if adapter_type not in OUTER_ADAPTER_TYPES:
        raise ValueError(f"Unsupported outer adapter_type: {adapter_type}")
    return adapter_type


class Adapter(nn.Module):
    def __init__(self, hidden_size: int, adapter_type: str) -> None:
        super().__init__()
        adapter_type = normalize_inner_adapter_type(adapter_type)
        self.adapter_type = adapter_type
        self.is_linear = adapter_type in {"linear_adapter", "linear_res_adapter"}
        self.proj1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU() if not self.is_linear else None
        self.proj2 = nn.Linear(hidden_size, hidden_size) if not self.is_linear else None
        self.use_residual = adapter_type in {"linear_res_adapter", "res_adapter", "ln_res_adapter"}
        self.pre_ln = nn.LayerNorm(hidden_size) if adapter_type == "ln_res_adapter" else None
        self.post_ln = nn.LayerNorm(hidden_size) if adapter_type == "ln_res_adapter" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_ln(x) if self.pre_ln is not None else x
        if self.is_linear:
            out = self.proj1(h)
        else:
            out = self.proj2(self.act(self.proj1(h)))
        if self.use_residual:
            out = x + out
        if self.post_ln is not None:
            out = self.post_ln(out)
        return out


class CrossModelAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, adapter_type: str) -> None:
        super().__init__()
        adapter_type = normalize_outer_adapter_type(adapter_type)
        self.adapter_type = adapter_type
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.is_linear = adapter_type in {"outer_linear_adapter", "outer_linear_res_adapter"}
        self.use_ln = adapter_type in {"outer_ln_adapter", "outer_ln_res_adapter"}
        self.use_residual = adapter_type in {"outer_linear_res_adapter", "outer_res_adapter", "outer_ln_res_adapter"}

        hidden_dim = out_dim * 2 if self.use_ln else out_dim
        self.proj1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU() if not self.is_linear else None
        self.proj2 = nn.Linear(hidden_dim, out_dim) if not self.is_linear else None

        self.ln_source = nn.LayerNorm(in_dim) if self.use_ln else None
        self.ln_target = nn.LayerNorm(out_dim) if self.use_ln else None
        self.residual_proj = nn.Linear(in_dim, out_dim) if self.use_residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_source(x) if self.ln_source is not None else x
        if self.is_linear:
            out = self.proj1(h)
        else:
            out = self.proj2(self.act(self.proj1(h)))
        if self.residual_proj is not None:
            out = out + self.residual_proj(x)
        if self.ln_target is not None:
            out = self.ln_target(out)
        return out

# Frozen backbone weight offloading

class FrozenWeightOffload:
    """Keep a frozen model on CPU and execute its modules on one GPU.

    Only frozen parameters may use these hooks. Autograd's saved tensors are
    stored on CPU and restored for backward, preserving gradients to incoming
    latent tensors. Trainable backbone parameters use ordinary GPU placement.
    This is an explicit memory profile, never an automatic OOM fallback.
    """
    def __init__(self, model, device):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Weight streaming is restricted to a frozen backbone.")
        self.model, self.device = model, torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Frozen weight streaming requires an allocated CUDA device.")
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("Load the streamed frozen model on CPU before attaching hooks.")
        self.enabled, self.pending, self.hooks, self.units = True, {}, [], {}
        covered = set()
        for module in model.modules():
            if module in covered:
                continue
            name = type(module).__name__
            atomic = ((hasattr(module, "mlp") and any(hasattr(module, key) for key in ("self_attn", "linear_attn", "attn")))
                      or name.endswith(("DecoderLayer", "EncoderLayer", "VisionBlock", "TransformerBlock"))
                      or isinstance(module, torch.nn.MultiheadAttention))
            owners = list(module.modules()) if atomic else [module]
            parameters = [(owner, key) for owner in owners for key, value in owner._parameters.items() if value is not None]
            buffers = [(owner, key) for owner in owners for key, value in owner._buffers.items() if value is not None]
            if parameters or buffers:
                self.pending[module] = []
                self.units[module] = parameters, buffers
                self.hooks.append(module.register_forward_pre_hook(self._before, with_kwargs=True))
                self.hooks.append(module.register_forward_hook(self._after, with_kwargs=True, always_call=True))
            if atomic:
                covered.update(owners[1:])
        core = getattr(model, "model", None)
        embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        text_config = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
        if core is not None and embed is not None and getattr(text_config, "hidden_size_per_layer_input", 0):
            # Gemma4Model.forward reads language_model.embed_tokens.weight directly after embed_tokens returns.
            embed_params = [(embed, key) for key, value in embed._parameters.items() if value is not None]
            embed_bufs = [(embed, key) for key, value in embed._buffers.items() if value is not None]
            if embed_params or embed_bufs:
                if core in self.units:
                    prev_params, prev_bufs = self.units[core]
                    self.units[core] = (prev_params + embed_params, prev_bufs + embed_bufs)
                else:
                    self.pending[core] = []
                    self.units[core] = (embed_params, embed_bufs)
                    self.hooks.append(core.register_forward_pre_hook(self._before, with_kwargs=True))
                    self.hooks.append(core.register_forward_hook(self._after, with_kwargs=True, always_call=True))
        model._offload_execution_device = self.device
        model._frozen_weight_offloader = self

    def _before(self, module, args, kwargs):
        if not self.enabled:
            return
        parameter_keys, buffer_keys = self.units[module]
        parameters = [(owner, name, owner._parameters[name]) for owner, name in parameter_keys]
        buffers = [(owner, name, owner._buffers[name]) for owner, name in buffer_keys]
        self.pending[module].append((parameters, buffers))
        try:
            for owner, name, parameter in parameters:
                if parameter is not None:
                    if parameter.requires_grad:
                        raise ValueError("A frozen streamed parameter became trainable.")
                    owner._parameters[name] = torch.nn.Parameter(parameter.to(self.device), requires_grad=False)
            for owner, name, buffer in buffers:
                if buffer is not None:
                    owner._buffers[name] = buffer.to(self.device)
        except BaseException:
            for owner, name, parameter in parameters:
                owner._parameters[name] = parameter
            for owner, name, buffer in buffers:
                owner._buffers[name] = buffer
            self.pending[module].pop()
            raise

    def _after(self, module, args, kwargs, output):
        if self.enabled and self.pending[module]:
            parameters, buffers = self.pending[module].pop()
            for owner, name, parameter in parameters:
                owner._parameters[name] = parameter
            for owner, name, buffer in buffers:
                owner._buffers[name] = buffer
        return output

    def saved_tensors(self):
        if torch.is_grad_enabled():
            return torch.autograd.graph.save_on_cpu(pin_memory=False)
        return nullcontext()

    def embedding_on_cpu(self, ids):
        """Preserve the native embedding scale when building fixed alignment."""
        if any(self.pending.values()):
            raise RuntimeError("CPU embedding lookup cannot interrupt an active forward.")
        self.enabled = False
        try:
            return self.model.get_input_embeddings()(ids.to("cpu"))
        finally:
            self.enabled = True

    @contextmanager
    def suspend_for_eval(self, *other_models):
        """Stage the frozen model on GPU while moving co-resident GPU models to CPU for eval."""
        if torch.is_grad_enabled():
            raise RuntimeError("suspend_for_eval requires torch.no_grad().")
        if any(self.pending.values()):
            raise RuntimeError("Cannot suspend weight streaming during an active forward.")
        saved_params, saved_bufs = [], []
        seen_params, seen_bufs = set(), set()
        for other in other_models:
            if other is None:
                continue
            for param in other.parameters():
                if param.grad is not None and param.grad.device.type == "cuda":
                    raise RuntimeError("Clear CUDA gradients before suspend_for_eval.")
                if id(param) not in seen_params and param.device.type == "cuda":
                    seen_params.add(id(param))
                    saved_params.append((param, param.device))
            for buf in other.buffers():
                if id(buf) not in seen_bufs and buf.device.type == "cuda":
                    seen_bufs.add(id(buf))
                    saved_bufs.append((buf, buf.device))
        try:
            for param, _ in saved_params:
                param.data = param.data.to("cpu")
            for buf, _ in saved_bufs:
                buf.data = buf.data.to("cpu")
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(idx)
                torch.cuda.empty_cache()
            self.enabled = False
            self.model.to(self.device)
            yield
        finally:
            self.model.to("cpu")
            self.enabled = True
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(idx)
                torch.cuda.empty_cache()
            for param, dev in saved_params:
                param.data = param.data.to(dev)
            for buf, dev in saved_bufs:
                buf.data = buf.data.to(dev)
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(idx)

# Native latent communication tools

QUESTIONS = {
    "mortality": "Does this patient die in the hospital?",
    "los": "Will this patient stay in the ICU for more than 7 days?",
    "mortality24": "Will this patient die during this ICU stay?",
    "aki": "Has this patient developed acute kidney injury within the past 6 hours, or will they develop it within the next 6 hours?",
    "sepsis": "Has this patient developed sepsis within the past 6 hours, or will they develop it within the next 6 hours?",
}
ANSWER = "Answer only using one word - Yes or No\nAnswer:"
PLAN = "Assess the clinical question using only the supplied evidence. State relevant findings and uncertainty. Do not invent findings. Return a concise assessment only."
TEACHER = "Write a concise rationale grounded in the supplied evidence for this outcome. State uncertainty where the evidence is insufficient. Do not invent findings. Return the rationale only."


def sample_key(patient):
    return str(patient.get("sample_id", patient["stay_id"]))


def signature(card):
    return hashlib.sha256(json.dumps(card, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cached_image_positions(core, inputs, previous_length):
    """Append a new image prompt using native spatial positions and prior offsets."""
    native = getattr(core, "get_rope_index", None)
    if not callable(native):
        raise RuntimeError("Native Qwen cached image input requires its public get_rope_index API.")
    accepted = inspect.signature(native).parameters
    names = {"input_ids", "attention_mask", "image_grid_thw", "video_grid_thw", "mm_token_type_ids", "second_per_grid_ts"}
    kwargs = {key: value for key, value in inputs.items() if key in names and key in accepted}
    positions, delta = native(**kwargs)
    old_delta = getattr(core, "rope_deltas", None)
    if old_delta is None:
        old_delta = delta * 0
    offset = previous_length + old_delta.to(positions).reshape(1, -1, 1)
    result = dict(inputs)
    result["position_ids"] = positions + offset
    core.rope_deltas = old_delta.to(delta) + delta
    return result


def messages(patient, task, access, *, agent="predictor", incoming=None, instruction=ANSWER, outcome=None, incoming_first=False):
    """Only permitted views enter the chat; labels enter only explicit training teachers."""
    text = ["Task: " + task_question(task, patient=patient), "Modality expert: " + agent]
    if patient.get("prediction_hour") is not None:
        text.append("Prediction hour: " + str(patient["prediction_hour"]))
    elif task in {"aki", "sepsis"}:
        raise ValueError("Hourly predictions require a prediction hour.")
    if outcome is not None:
        text.append("Known outcome: " + outcome)
    content = []
    for modality, permission in access.items():
        view = get_modality_view(patient, modality, permission)
        text.append("\n" + modality.upper() + ":")
        if modality == "cxr":
            if view["image"] is not None:
                content.append({"type": "image", "image": view["image"]})
                text.append("Image attached.")
            else:
                text.append("Not available.")
        else:
            text.append(view["text"] if view["available"] else "Not available.")
    if incoming:
        if incoming_first:
            text.insert(0, "Incoming information:\n" + incoming + "\n")
        else:
            text.append("\nIncoming information:\n" + incoming)
    text.append("\n" + instruction)
    content.append({"type": "text", "text": "\n".join(text)})
    return [{"role": "system", "content": [{"type": "text", "text": "You are an expert ICU risk prediction model. Use only your permitted evidence and incoming information."}]},
            {"role": "user", "content": content}]


class NativeEngine:
    """Causal teacher forcing, real caches and differentiable continuous inputs.

    Individual sequences are executed inside each patient batch so that variable
    trajectory lengths and multimodal cache ownership remain explicit.
    """
    def __init__(self, model, processor, args):
        self.bridge = ContinuousBackbone(model, processor, args)
        self.model, self.processor, self.args = model, processor, args
        self.width, self.device = self.bridge.width, self.bridge.device
        self.yes_id, self.no_id = self.bridge.yes_id, self.bridge.no_id
        self.tokenizer = processor.tokenizer
        self.usage = {"input_positions": 0, "latent_positions": 0,
                      "generated_positions": 0, "generated_text_tokens": 0, "input_images": 0}

    def logits(self, hidden):
        head = self.bridge.head
        offloader = getattr(self.model, "_frozen_weight_offloader", None)
        device = self.device if offloader is not None else head.weight.device
        if offloader is not None:
            with offloader.saved_tensors():
                result = head(hidden.to(device=device, dtype=head.weight.dtype)).float()
        else:
            result = head(hidden.to(device=device, dtype=head.weight.dtype)).float()
        cap = getattr(self.bridge.text_config, "final_logit_softcapping", None)
        return torch.tanh(result / cap) * cap if cap else result

    @staticmethod
    def cache_length(cache):
        if cache is None:
            return 0
        method = getattr(cache, "get_seq_length", None)
        if callable(method):
            return int(method())
        return int(cache[0][0].shape[-2])

    def _call(self, inputs, locations, slots, cache=None, use_cache=False, need_logits=True):
        length = self.cache_length(cache)
        if self.bridge.family == "qwen3_5":
            # RoPE offsets belong to this cache, not the last unrelated patient.
            if not length:
                self.bridge.core.rope_deltas = None
            elif hasattr(cache, "_agenti_rope_deltas"):
                self.bridge.core.rope_deltas = cache._agenti_rope_deltas
        if length:
            inputs = dict(inputs)
            if self.bridge.family == "qwen3_5" and inputs.get("image_grid_thw") is not None:
                inputs = cached_image_positions(self.bridge.core, inputs, length)
            current = inputs["input_ids"].shape[1]
            inputs["attention_mask"] = torch.ones((1, length + current), device=self.device, dtype=torch.long)
            if self.bridge.family == "qwen3_5" and "position_ids" not in inputs:
                # Some native releases infer one position per attention-mask entry.
                # Cached calls carry a full mask but only the new token(s).
                positions = torch.arange(length, length + current, device=self.device)[None]
                delta = getattr(self.bridge.core, "rope_deltas", None)
                if delta is not None:
                    positions = positions + delta.to(positions).reshape(-1, 1)
                inputs["position_ids"] = positions[None].expand(3, -1, -1)
            if self.bridge.family == "gemma4":
                inputs["position_ids"] = torch.arange(length, length + current, device=self.device)[None]
        self.bridge.check_length(length + inputs["input_ids"].shape[1])
        offloader = getattr(self.model, "_frozen_weight_offloader", None)
        if offloader is not None:
            with offloader.saved_tensors():
                value = self.bridge._run(inputs, [locations], [slots], return_features=True,
                                         use_cache=use_cache, past_key_values=cache, skip_head=not need_logits)
        else:
            value = self.bridge._run(inputs, [locations], [slots], return_features=True,
                                     use_cache=use_cache, past_key_values=cache, skip_head=not need_logits)
        hidden, logits, returned_cache = value["hidden"], value["answer_logits"], value["cache"]
        if use_cache and returned_cache is None:
            raise RuntimeError("The native model did not return its communication cache.")
        if use_cache and self.bridge.family == "qwen3_5":
            delta = getattr(self.bridge.core, "rope_deltas", None)
            returned_cache._agenti_rope_deltas = None if delta is None else delta.detach().clone()
        if not torch.isfinite(hidden).all() or logits is not None and not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite native baseline features.")
        return hidden, logits, returned_cache

    def features(self, conversation, slots=None, target_ids=None, cache=None, use_cache=False, need_logits=True):
        slots = slots or {}
        inputs, images = self.bridge.prepare([conversation], check_length=False)
        inputs, locations = self.bridge._prepare_slots(inputs, [slots])
        prefix = inputs["input_ids"].shape[1]
        target_ids = [] if target_ids is None else list(target_ids)
        if target_ids:
            original = inputs["input_ids"].shape
            for key, value in list(inputs.items()):
                if torch.is_tensor(value) and value.ndim == 2 and value.shape == original:
                    tail = target_ids if key == "input_ids" else [1 if key == "attention_mask" else 0] * len(target_ids)
                    inputs[key] = torch.cat([value, torch.tensor([tail], dtype=value.dtype, device=value.device)], dim=1)
            if self.bridge.family == "gemma4":
                inputs["position_ids"] = torch.arange(inputs["input_ids"].shape[1], device=self.device)[None]
        hidden, logits, returned_cache = self._call(inputs, locations[0], slots, cache, use_cache, need_logits)
        self.usage["input_positions"] += inputs["input_ids"].shape[1]
        self.usage["latent_positions"] += sum(len(value) for value in slots.values())
        self.usage["input_images"] += images[0]
        prediction_states = hidden[0, prefix-1:prefix+len(target_ids)-1] if target_ids else hidden[0, -1:]
        return {"logits": self.logits(prediction_states) if target_ids and need_logits else logits,
                "states": prediction_states.to(self.device), "last": hidden[0, -1:].to(self.device),
                "assistant_states": hidden[0, prefix:prefix+len(target_ids)].to(self.device),
                "slot_states": {name: hidden[0, where].to(self.device) for name, where in locations[0].items()},
                "cache": returned_cache, "target_ids": target_ids}

    def step(self, cache, *, token=None, latent=None, need_logits=True):
        if (token is None) == (latent is None):
            raise ValueError("A cache step requires exactly one token or one latent vector.")
        ids = torch.tensor([[self.bridge.placeholder if token is None else token]], device=self.device)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.bridge.family == "gemma4":
            inputs["position_ids"] = torch.zeros_like(ids)
        slots = {"latent": latent} if latent is not None else {}
        locations = {"latent": [0]} if latent is not None else {}
        hidden, logits, returned_cache = self._call(inputs, locations, slots, cache, True, need_logits)
        self.usage["input_positions"] += 1
        self.usage["latent_positions"] += int(latent is not None)
        return {"last": hidden[0, -1:].to(self.device), "logits": logits, "cache": returned_cache}

    def _call_batch(self, inputs, locations, slots_batch, cache=None, use_cache=False, need_logits=True):
        """Batched cached forward for inference rollouts without cross-agent cache handoff."""
        length = self.cache_length(cache)
        batch_size = inputs["input_ids"].shape[0]
        if self.bridge.family == "qwen3_5":
            if not length:
                self.bridge.core.rope_deltas = None
            elif hasattr(cache, "_agenti_rope_deltas"):
                self.bridge.core.rope_deltas = cache._agenti_rope_deltas
        if length:
            inputs = dict(inputs)
            current = inputs["input_ids"].shape[1]
            prev_mask = getattr(cache, "_agenti_attention_mask", None)
            if prev_mask is not None and prev_mask.shape[0] == batch_size:
                inputs["attention_mask"] = torch.cat(
                    [prev_mask, torch.ones((batch_size, current), device=self.device, dtype=prev_mask.dtype)], dim=1
                )
            else:
                inputs["attention_mask"] = torch.ones((batch_size, length + current), device=self.device, dtype=torch.long)
            if self.bridge.family == "qwen3_5" and "position_ids" not in inputs:
                positions = torch.arange(length, length + current, device=self.device)[None].expand(batch_size, -1)
                delta = getattr(self.bridge.core, "rope_deltas", None)
                if delta is not None:
                    positions = positions + delta.to(positions).reshape(batch_size, 1)
                inputs["position_ids"] = positions[None].expand(3, -1, -1)
            if self.bridge.family == "gemma4":
                next_pos = getattr(cache, "_agenti_next_pos", None)
                if next_pos is not None and next_pos.shape[0] == batch_size:
                    inputs["position_ids"] = next_pos + torch.arange(current, device=self.device)[None]
                else:
                    inputs["position_ids"] = torch.arange(length, length + current, device=self.device)[None].expand(batch_size, -1)
        self.bridge.check_length(length + inputs["input_ids"].shape[1])
        offloader = getattr(self.model, "_frozen_weight_offloader", None)
        if offloader is not None:
            with offloader.saved_tensors():
                value = self.bridge._run(inputs, locations, slots_batch, return_features=True,
                                         use_cache=use_cache, past_key_values=cache, skip_head=not need_logits)
        else:
            value = self.bridge._run(inputs, locations, slots_batch, return_features=True,
                                     use_cache=use_cache, past_key_values=cache, skip_head=not need_logits)
        hidden, logits, returned_cache = value["hidden"], value["answer_logits"], value["cache"]
        if use_cache and returned_cache is None:
            raise RuntimeError("The native model did not return its communication cache.")
        if use_cache:
            returned_cache._agenti_attention_mask = inputs["attention_mask"].detach()
            if not length:
                returned_cache._agenti_next_pos = inputs["attention_mask"].sum(dim=1, keepdim=True).to(dtype=torch.long)
            else:
                prev_pos = getattr(cache, "_agenti_next_pos", None)
                returned_cache._agenti_next_pos = (
                    prev_pos + inputs["input_ids"].shape[1]
                    if prev_pos is not None
                    else torch.full((batch_size, 1), length + inputs["input_ids"].shape[1], device=self.device, dtype=torch.long)
                )
            if self.bridge.family == "qwen3_5":
                delta = getattr(self.bridge.core, "rope_deltas", None)
                returned_cache._agenti_rope_deltas = None if delta is None else delta.detach().clone()
        if not torch.isfinite(hidden).all() or logits is not None and not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite native baseline features.")
        return hidden, logits, returned_cache

    def features_batch(self, conversations, slots_batch=None, use_cache=False, need_logits=True):
        slots_batch = slots_batch or [{} for _ in conversations]
        inputs, images = self.bridge.prepare(conversations, check_length=False)
        inputs, locations = self.bridge._prepare_slots(inputs, slots_batch)
        hidden, logits, returned_cache = self._call_batch(inputs, locations, slots_batch, None, use_cache, need_logits)
        self.usage["input_positions"] += int(inputs["attention_mask"].sum())
        self.usage["latent_positions"] += sum(len(value) for row in slots_batch for value in row.values())
        self.usage["input_images"] += sum(images)
        return {"logits": logits, "last": hidden[:, -1:, :].to(self.device), "cache": returned_cache}

    def step_batch(self, cache, latents, need_logits=False):
        batch_size = latents.shape[0]
        ids = torch.full((batch_size, 1), self.bridge.placeholder, device=self.device, dtype=torch.long)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.bridge.family == "gemma4":
            inputs["position_ids"] = torch.zeros_like(ids)
        slots_batch = [{"latent": latents[i:i+1]} for i in range(batch_size)]
        locations = [{"latent": [0]} for _ in range(batch_size)]
        hidden, logits, returned_cache = self._call_batch(inputs, locations, slots_batch, cache, True, need_logits)
        self.usage["input_positions"] += batch_size
        self.usage["latent_positions"] += batch_size
        return {"last": hidden[:, -1:, :].to(self.device), "logits": logits, "cache": returned_cache}

    def step_batch_tokens(self, cache, token_ids, need_logits=True):
        batch_size = token_ids.shape[0]
        ids = token_ids.to(device=self.device, dtype=torch.long).unsqueeze(1)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.bridge.family == "gemma4":
            inputs["position_ids"] = torch.zeros_like(ids)
        slots_batch = [{} for _ in range(batch_size)]
        locations = [{} for _ in range(batch_size)]
        hidden, logits, returned_cache = self._call_batch(inputs, locations, slots_batch, cache, True, need_logits)
        self.usage["input_positions"] += batch_size
        return {"last": hidden[:, -1:, :].to(self.device), "logits": logits, "cache": returned_cache}

    def generate_batch_trajectories(self, conversations, max_tokens=None):
        """Batched greedy rollout returning per-row hidden state trajectories [T_i, width]."""
        maximum = self.args.max_new_tokens if max_tokens is None else max_tokens
        outputs = self.features_batch(conversations, use_cache=True, need_logits=True)
        batch_size = len(conversations)
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        special = set(self.tokenizer.all_special_ids)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else (next(iter(eos_ids)) if eos_ids else 0)
        finished = [False] * batch_size
        states = [[] for _ in range(batch_size)]
        for step in range(maximum):
            next_tokens = outputs["logits"].argmax(dim=-1)
            feed = []
            for i in range(batch_size):
                if finished[i]:
                    feed.append(pad_id)
                    continue
                tok = int(next_tokens[i].item())
                if tok in eos_ids:
                    finished[i] = True
                    feed.append(pad_id)
                else:
                    states[i].append(outputs["last"][i])
                    self.usage["generated_positions"] += 1
                    self.usage["generated_text_tokens"] += int(tok not in special)
                    feed.append(tok)
            if all(finished) or step == maximum - 1:
                break
            outputs = self.step_batch_tokens(
                outputs["cache"],
                torch.tensor(feed, device=self.device, dtype=torch.long),
                need_logits=True,
            )
        return [torch.cat(s, dim=0) if s else outputs["last"][i][:0] for i, s in enumerate(states)]

    def generate(self, conversation, slots=None, *, stop_at_answer=False, max_tokens=None):
        """Greedy native rollout; appends \\nAnswer: on cache if stop_at_answer reaches EOS/cap early."""
        maximum = self.args.max_new_tokens if max_tokens is None else max_tokens
        outputs = self.features(conversation, slots, use_cache=True)
        tokens, states = [], []
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        special = set(self.tokenizer.all_special_ids)
        hit_eos = False
        for _ in range(maximum):
            token = int(outputs["logits"].argmax(-1).item())
            if token in eos:
                hit_eos = True
                break
            tokens.append(token); states.append(outputs["last"])
            self.usage["generated_positions"] += 1
            self.usage["generated_text_tokens"] += int(token not in special)
            outputs = self.step(outputs["cache"], token=token)
            if stop_at_answer:
                tail = self.tokenizer.decode(tokens[-12:], skip_special_tokens=True)
                if re.search(r"(?:\*\*)?\bAnswer:(?:\*\*)?\s*$", tail):
                    text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                    return {**outputs, "ids": tokens, "text": text, "trajectory": torch.cat(states)}
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if stop_at_answer:
            # Reasoning finished without emitting an explicit Answer: suffix; append the boundary
            # onto the same KV cache so the Yes/No logits are still scored after the reasoning.
            boundary_ids = self.tokenizer.encode("\nAnswer:", add_special_tokens=False)
            for tid in boundary_ids:
                tokens.append(int(tid))
                states.append(outputs["last"])
                outputs = self.step(outputs["cache"], token=int(tid))
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            return {**outputs, "ids": tokens, "text": text, "trajectory": torch.cat(states),
                    "answer_boundary_appended": True, "hit_generation_cap": not hit_eos}
        traj = torch.cat(states) if states else outputs["last"][:0]
        return {**outputs, "ids": tokens, "text": text, "trajectory": traj, "hit_generation_cap": not hit_eos}


class FixedAlignment:
    """LatentMAS's untrained vocabulary ridge map and native embedding norm."""
    def __init__(self, engine, ridge=1e-5):
        bridge = engine.bridge
        source = bridge.head.weight.detach()
        target = bridge.embedding.weight.detach()
        if source.shape != target.shape:
            raise ValueError("Latent alignment requires matching input/output vocabularies.")
        gram = torch.zeros((engine.width, engine.width), device=engine.device, dtype=torch.float32)
        cross = torch.zeros_like(gram)
        norms = 0.0
        with torch.no_grad():
            for start in range(0, len(source), 2048):
                x = source[start:start+2048].to(gram)
                ids = torch.arange(start, min(start+2048, len(target)), device=engine.device)
                offloader = getattr(engine.model, "_frozen_weight_offloader", None)
                y = (offloader.embedding_on_cpu(ids).to(gram) if offloader else bridge.embed_tokens(ids).float())
                gram.addmm_(x.T, x); cross.addmm_(x.T, y)
                norms += float(y.norm(dim=-1).sum())
            gram.diagonal().add_(ridge)
            self.matrix = torch.linalg.solve(gram, cross)
        self.norm = norms / len(target)

    def __call__(self, hidden):
        output = hidden.float() @ self.matrix
        return (output * (self.norm / output.norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(hidden.dtype)

# Baseline tools and architecture

METHOD_TOOLS = {
    "latentmas": ["aligned_latent_rollout", "predict"],
    "interlat": ["interlat_send", "interlat_receive", "predict"],
    "latcom": ["aligned_latent_rollout", "latcom_compress", "latcom_receive", "predict"],
    "recursivemas": ["recursive_inner", "recursive_outer", "predict"],
}


def resolve_card_layout(card, args):
    """Use one method card with an explicit layout for each modality setting."""
    card = deepcopy(card)
    if not isinstance(card, dict) or "layouts" not in card:
        return card
    layouts = card.pop("layouts")
    key = "ehr_dx" if "dx" in args.modalities else "mimic"
    if not isinstance(layouts, dict) or set(layouts) != {"mimic", "ehr_dx"} or not isinstance(layouts[key], dict):
        raise ValueError("A shared baseline card requires mimic and ehr_dx layouts.")
    if set(layouts[key]) - {"name", "description", "agents", "schedule", "edges"}:
        raise ValueError("Layouts may change agent declarations, not training settings.")
    card.update(layouts[key])
    return card


def validate_card(card, args):
    card = resolve_card_layout(card, args)
    allowed = {"schema_version", "name", "description", "execution_mode", "method", "agents", "baseline", "training", "provenance"}
    if set(card) - allowed or card.get("schema_version") != 5 or card.get("execution_mode") != "latent_baseline":
        raise ValueError("Use a schema 5 latent_baseline card.")
    method = card.get("method")
    if method not in METHOD_TOOLS or not card.get("agents"):
        raise ValueError("Unknown baseline family or empty modality expert list.")
    ids = []
    for agent in card["agents"]:
        if set(agent) != {"id", "data_access", "tools"}:
            raise ValueError("Baseline agents declare id, data_access and tools.")
        if agent["id"] in ids or not agent["id"].isidentifier():
            raise ValueError("Modality expert IDs must be unique identifiers.")
        ids.append(agent["id"])
        if any(k not in args.modalities or v != "all" for k, v in agent["data_access"].items()):
            raise ValueError("Each expert may read only its enabled raw modality.")
        if set(agent["tools"]) - set(METHOD_TOOLS[method]):
            raise ValueError("The card requests a tool outside its baseline family.")
    experts = [a for a in card["agents"] if a["data_access"]]
    predictors = [a for a in card["agents"] if "predict" in a["tools"]]
    if len(experts) != len(args.modalities) or any(set(a["data_access"]) != {a["id"]} for a in experts):
        raise ValueError("Use exactly one expert per enabled modality.")
    if len(predictors) != 1 or (method in {"interlat", "latcom"} and predictors[0]["data_access"]):
        raise ValueError("Use one final predictor; Interlat and LatCom predictors receive no raw evidence.")
    cfg = card.get("baseline", {})
    fields = {"latentmas": {"latent_steps", "alignment_ridge"}, "interlat": {"attention_heads"},
              "latcom": {"latent_steps", "slots", "alignment_ridge", "slot_initialization"},
              "recursivemas": {"latent_steps", "recursive_rounds"}}[method]
    if set(cfg) != fields:
        raise ValueError("Baseline settings must match the selected family: " + str(sorted(fields)))
    for key in fields & {"latent_steps", "slots", "recursive_rounds", "attention_heads"}:
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError("Baseline budgets must be explicit positive integers.")
    if method == "latcom" and cfg.get("slot_initialization") != "gaussian_0.02":
        raise ValueError("LatCom uses the approved Gaussian slot initialization.")
    if getattr(args, "load_in_4bit", False):
        raise ValueError("No quantized adaptation is selected for these baselines.")
    if getattr(args, "do_sample", False):
        raise ValueError("These clinical baseline cards use greedy decoding; stochastic generation was not selected.")
    phases = {"latentmas": set(), "interlat": {"interlat"}, "latcom": {"latcom_stage1", "latcom_stage2"},
              "recursivemas": {"recursive_inner", "recursive_outer"}}[method]
    if set(card.get("training", {})) != phases:
        raise ValueError("Declare exactly the training stages of the selected baseline.")
    for settings in card["training"].values():
        if any(type(settings.get(k)) is not int or settings[k] < 1 for k in ("epochs", "batch_size", "gradient_accumulation_steps")):
            raise ValueError("Phase epochs, logical batch and accumulation must be positive integers.")
        rate = settings.get("learning_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate < float("inf"):
            raise ValueError("A phase learning rate must be finite and positive.")
    return card


def artifact(path, filename):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return path
    found = list(path.rglob(filename))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {filename} under {path}; found {len(found)}.")
    return found[0]


def checkpoint_info(path):
    location = artifact(path, "baseline_checkpoint.json")
    value = json.loads(location.read_text())
    if value.get("protocol") != "clinical_latent_baselines_v1" or value.get("status") != "completed":
        raise ValueError("Not a completed clinical baseline checkpoint.")
    for key in ("adapter_path", "model_path"):
        if value.get(key):
            p = Path(value[key])
            value[key] = str(p if p.is_absolute() else location.parent / p)
            if not Path(value[key]).exists():
                raise FileNotFoundError(value[key])
    return value


def validate_checkpoint(saved, card, args, phase):
    method = card["method"]
    final_phase = {"interlat": "interlat", "latcom": "latcom_stage2", "recursivemas": "recursive_outer"}.get(method)
    if phase == "inference" and saved.get("phase") != final_phase:
        raise ValueError("Inference requires the completed final baseline training phase.")
    for key, expected in {"method": method, "model_id": args.model_id, "task": args.task,
                          "dataset": args.dataset, "cohort": getattr(args, "cohort", None), "seed": args.seed,
                          "card_signature": signature(card)}.items():
        if saved.get(key) != expected:
            raise ValueError("Baseline checkpoint identity mismatch: " + key)


class BaselineToolbox:
    """Execute each method's communication mechanism without text routing substitutes."""
    def __init__(self, architecture):
        self.owner = architecture
        self.events = []

    def begin(self, patient):
        self.events = []
        self.current_sample = sample_key(patient)

    def event(self, tool, agent=None, **fields):
        value = {"tool": tool, "agent_id": agent, "sample_id": getattr(self, "current_sample", None), **fields}
        self.events.append(value)
        path = getattr(self.owner.args, "trace_events_path", None)
        if path:
            with Path(path).open("a") as handle:
                handle.write(json.dumps(value) + "\n")

    def aligned_latent_rollout(self, patient, agent, engine, alignment, cache=None):
        cfg, args = self.owner.config, self.owner.args
        result = engine.features(messages(patient, args.task, agent["data_access"], agent=agent["id"], instruction=PLAN),
                                 cache=cache, use_cache=True, need_logits=False)
        states = []
        for _ in range(cfg["latent_steps"]):
            latent = alignment(result["last"])
            states.append(latent)
            result = engine.step(result["cache"], latent=latent, need_logits=False)
        self.event("aligned_latent_rollout", agent["id"], source_sample_id=sample_key(patient), positions=len(states))
        return torch.cat(states), result["cache"]

    def interlat_send(self, patient, agent, plan_ids=None):
        owner = self.owner
        conversation = messages(patient, owner.args.task, agent["data_access"], agent=agent["id"], instruction=PLAN)
        with torch.no_grad():
            if plan_ids is None:
                max_plan = min(owner.args.max_new_tokens, getattr(owner.args, "teacher_max_new_tokens", None) or owner.args.max_new_tokens)
                output = owner.sender.generate(conversation, max_tokens=max_plan)
                trajectory, plan_ids = output["trajectory"], output["ids"]
            else:
                output = owner.sender.features(conversation, target_ids=plan_ids, need_logits=False)
                trajectory = output["states"]
        self.event("interlat_send", agent["id"], source_sample_id=sample_key(patient), positions=len(trajectory))
        return trajectory.detach(), plan_ids

    def interlat_receive(self, patient, hidden, *, plans=None, target=None, training=False):
        owner = self.owner
        processed = owner.blocks["interlat"].process_hidden_states(hidden[None]).squeeze(0).clamp(-10, 10)
        if training:
            embeddings = owner.engine.bridge.embedding(torch.tensor(plans, device=owner.engine.device))
            ratio = float(torch.randint(1, 10, ()).item()) / 10
            processed = owner.blocks["interlat"].adaptive_mix_with_balanced_distribution(processed, embeddings, ratio)
        chat = messages(patient, owner.args.task, {}, incoming="<bop>\n[[INTERLAT]]\n<eop>")
        output = owner.engine.features(chat, {"[[INTERLAT]]": processed}, target_ids=target)
        self.event("interlat_receive", positions=len(processed))
        return output

    def latcom_compress(self, patient, latents):
        owner = self.owner
        parts, slots = [], {}
        for index, (name, values) in enumerate(latents):
            marker = f"[[SOURCE_{index}]]"
            parts.append("Sender " + name + ":\n" + marker + "\nEnd sender.\n")
            slots[marker] = values
        parts.append("Compressed readout slots:\n[[SLOTS]]")
        slots["[[SLOTS]]"] = owner.blocks["slots"]["queries"]
        chat = messages(patient, owner.args.task, {}, agent="compressor",
                        incoming="\n".join(parts), instruction="Fuse task relevant evidence into the readout slots.")
        output = owner.compressor.features(chat, slots, need_logits=False)
        self.event("latcom_compress", input_positions=sum(len(v) for _, v in latents), output_positions=owner.config["slots"])
        return output["slot_states"]["[[SLOTS]]"]

    def latcom_receive(self, patient, slots, target=None):
        owner = self.owner
        instruction = "Explain your reasoning using the incoming evidence, then write Answer: followed by exactly Yes or No."
        chat = messages(patient, owner.args.task, {}, incoming="[[COMPRESSED]]", instruction=instruction, incoming_first=True)
        if target is None:
            output = owner.engine.generate(chat, {"[[COMPRESSED]]": slots}, stop_at_answer=True)
        else:
            output = owner.engine.features(chat, {"[[COMPRESSED]]": slots}, target_ids=target)
        self.event("latcom_receive", reasoning_before_prediction=True)
        return output

    def recursive_inner(self, patient, agent, incoming=None, target_ids=None):
        owner = self.owner
        marker = "[[RECURSIVE]]" if incoming is not None else None
        chat = messages(patient, owner.args.task, agent["data_access"], agent=agent["id"], incoming=marker, instruction=PLAN)
        slots = {marker: incoming} if marker else {}
        if target_ids is not None:
            output = owner.engine.features(chat, slots, target_ids=target_ids, need_logits=False)
            hidden = output["assistant_states"]
        else:
            output = owner.engine.features(chat, slots, use_cache=True, need_logits=False)
            states = []
            for _ in range(owner.config["latent_steps"]):
                latent = owner.blocks["inner"][agent["id"]](output["last"].to(dtype=owner.engine.bridge.dtype))
                states.append(latent)
                output = owner.engine.step(output["cache"], latent=latent, need_logits=False)
            self.event("recursive_inner", agent["id"], positions=len(states))
            return torch.cat(states)
        self.event("recursive_inner", agent["id"], teacher_forced=True, positions=len(hidden))
        return owner.blocks["inner"][agent["id"]](hidden[:owner.config["latent_steps"]].to(dtype=owner.engine.bridge.dtype))

    def recursive_outer(self, source, latent):
        result = self.owner.blocks["outer"][source](latent.to(dtype=self.owner.engine.bridge.dtype))
        self.event("recursive_outer", source, positions=len(result))
        return result


class BaselineArchitecture:
    def __init__(self, args, model, processor, system_card):
        self.args, self.model, self.processor = args, model, processor
        self.system_card = validate_card(system_card, args)
        self.method, self.config = self.system_card["method"], self.system_card["baseline"]
        self.agents = [a for a in self.system_card["agents"] if a["data_access"]]
        self.phase = getattr(args, "baseline_phase", None) or "inference"
        self.training = False
        if self.method == "interlat":
            processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<bop>", "<eop>"]})
            if len(processor.tokenizer) != model.get_input_embeddings().weight.shape[0]:
                # Stage embedding/head resize on CPU and sync all CUDA devices to avoid
                # multi-GPU async realloc/free races under expandable_segments.
                if torch.cuda.is_available():
                    for _idx in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(_idx)
                in_emb = model.get_input_embeddings()
                out_emb = model.get_output_embeddings()
                in_dev = in_emb.weight.device
                out_dev = out_emb.weight.device if out_emb is not None else None
                tied = out_emb is not None and (in_emb.weight is out_emb.weight)
                if in_dev.type == "cuda":
                    in_emb.to("cpu")
                if out_emb is not None and out_dev is not None and out_dev.type == "cuda":
                    out_emb.to("cpu")
                if torch.cuda.is_available():
                    for _idx in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(_idx)
                    torch.cuda.empty_cache()
                model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
                if in_dev.type == "cuda":
                    model.get_input_embeddings().to(in_dev)
                out_after = model.get_output_embeddings()
                if out_after is not None and out_dev is not None and out_dev.type == "cuda":
                    if tied:
                        model.tie_weights()
                    else:
                        out_after.to(out_dev)
                if torch.cuda.is_available():
                    for _idx in range(torch.cuda.device_count()):
                        torch.cuda.synchronize(_idx)
        self.engine = NativeEngine(model, processor, args)
        width, device = self.engine.width, self.engine.device
        self.blocks = nn.ModuleDict()
        self.sender = self.engine
        self.compressor = None
        resume_dir = getattr(args, "resume_from_checkpoint", None)
        saved_path = (
            str(Path(resume_dir) / "last")
            if (resume_dir and self.phase != "inference")
            else (getattr(args, "baseline_initial", None) or getattr(args, "latent_checkpoint", None))
        )
        self.saved = checkpoint_info(saved_path) if saved_path else None
        if self.saved:
            validate_checkpoint(self.saved, self.system_card, args, self.phase)
        if self.method == "interlat":
            self.blocks["interlat"] = ModelWithInsertedHiddenState(model, 1, width, num_heads=self.config["attention_heads"])
            self.blocks["interlat"].hidden_mha.to(device=device, dtype=self.engine.bridge.dtype)
            self.blocks["interlat"].pre_ln.to(device=device, dtype=self.engine.bridge.dtype)
            self.blocks["interlat"].post_ln.to(device=device, dtype=self.engine.bridge.dtype)
            self.blocks["interlat"].adaptive_proj.to(device=device, dtype=self.engine.bridge.dtype)
            large_offload_models = {"Qwen/Qwen3.5-27B", "google/medgemma-2-26B-A4B-it"}
            self.sender = self._second_model(
                frozen_cpu_offload=(self.phase == "interlat" and args.model_id in large_offload_models)
            )
        elif self.method == "recursivemas":
            self.blocks["inner"] = nn.ModuleDict({a["id"]: Adapter(width, "ln_res_adapter").to(device=device, dtype=self.engine.bridge.dtype) for a in self.agents})
            self.blocks["outer"] = nn.ModuleDict({a["id"]: CrossModelAdapter(width, width, "outer_ln_res_adapter").to(device=device, dtype=self.engine.bridge.dtype) for a in self.agents})
        elif self.method == "latcom":
            generator = torch.Generator(device=device).manual_seed(args.seed)
            self.blocks["slots"] = nn.ParameterDict({"queries": nn.Parameter(torch.randn((self.config["slots"], width), device=device, generator=generator) * .02)})
            max_mem = None
            if (self.phase in {"latcom_stage1", "latcom_stage2"}
                    and hasattr(self.model, "_frozen_weight_offloader")
                    and torch.cuda.is_available() and torch.cuda.device_count() == 2):
                # Reserve extra headroom on GPU 0, which also hosts FrozenWeightOffload receiver streaming and logits.
                max_mem = {0: "22GiB", 1: "36GiB"}
            self.compressor = self._second_model(
                weights=self.saved.get("model_path") if self.saved else None,
                max_memory=max_mem,
            )
        if self.saved:
            state = torch.load(self.saved["adapter_path"], map_location=device, weights_only=True)
            result = self.blocks.load_state_dict(state, strict=False)
            missing = [key for key in result.missing_keys if not key.startswith("interlat.base_model.")]
            if missing or result.unexpected_keys:
                raise ValueError("Baseline adapter state is incomplete: " + str(missing + result.unexpected_keys))
        if self.method in {"latentmas", "latcom"}:
            self.alignment = FixedAlignment(self.engine, self.config["alignment_ridge"])
        self.tools = BaselineToolbox(self)
        self.configure_phase()
        if self.saved and self.phase == "inference":
            self.learned_parameter_count = self.saved["metadata"].get("learned_parameters", self.saved["metadata"]["trainable_parameters"])
        else:
            self.learned_parameter_count = sum(p.numel() for p in self.trainable_parameters())

    def _second_model(self, weights=None, frozen_cpu_offload=False, max_memory=None):
        from backbones import load_continuous_backbone
        args = deepcopy(self.args)
        args.native_weights_path = weights
        args.native_frozen_cpu_offload = frozen_cpu_offload
        args.native_max_memory = max_memory
        model, processor = load_continuous_backbone(args)
        return NativeEngine(model, processor, args)

    def configure_phase(self):
        self.model.requires_grad_(False).eval()
        self.blocks.requires_grad_(False)
        if self.phase == "interlat":
            self.model.requires_grad_(True)
            self.blocks["interlat"].requires_grad_(True)
        elif self.phase == "recursive_inner":
            self.blocks["inner"].requires_grad_(True)
        elif self.phase == "recursive_outer":
            self.blocks["outer"].requires_grad_(True)
        elif self.phase in {"latcom_stage1", "latcom_stage2"}:
            self.blocks["slots"].requires_grad_(True)
            self.compressor.model.requires_grad_(False)
            self.compressor.model.model.requires_grad_(True)

    def trainable_parameters(self):
        parameters = list(self.blocks.parameters())
        if self.compressor is not None:
            parameters += list(self.compressor.model.parameters())
        seen = set()
        return [p for p in parameters if p.requires_grad and not (id(p) in seen or seen.add(id(p)))]

    def train(self, mode=True):
        self.training = bool(mode)
        self.blocks.train(mode)
        self.model.train(mode and self.phase == "interlat")
        if self.sender is not self.engine:
            self.sender.model.eval()
        if self.compressor is not None:
            self.compressor.model.train(mode and self.phase in {"latcom_stage1", "latcom_stage2"})
        return self

    def eval(self):
        return self.train(False)

    def predict_one(self, patient):
        self.tools.begin(patient)
        if self.method == "latentmas":
            cache = None
            for agent in self.agents[:-1]:
                _, cache = self.tools.aligned_latent_rollout(patient, agent, self.engine, self.alignment, cache)
            last = self.agents[-1]
            output = self.engine.features(messages(patient, self.args.task, last["data_access"], agent=last["id"]),
                                          cache=cache, use_cache=True)
        elif self.method == "interlat":
            latent = [self.tools.interlat_send(patient, a)[0] for a in self.agents]
            output = self.tools.interlat_receive(patient, torch.cat(latent))
        elif self.method == "latcom":
            latent = [(a["id"], self.tools.aligned_latent_rollout(patient, a, self.engine, self.alignment)[0])
                      for a in self.agents if a["id"] in patient["available_modalities"]]
            compressed = self.tools.latcom_compress(patient, latent)
            output = self.tools.latcom_receive(patient, compressed)
        else:
            incoming = None
            for _ in range(self.config["recursive_rounds"]):
                for agent in self.agents:
                    hidden = self.tools.recursive_inner(patient, agent, incoming)
                    incoming = self.tools.recursive_outer(agent["id"], hidden)
                final_hidden = hidden
            last = self.agents[-1]
            output = self.engine.features(messages(patient, self.args.task, last["data_access"], agent=last["id"], incoming="[[FINAL]]"),
                                          {"[[FINAL]]": final_hidden})
        return output["logits"][-1], list(self.tools.events)

    def _predict_recursivemas_batch(self, clean_batch):
        """Batched RecursiveMAS inference at inference_batch_size (3x faster than bs=1)."""
        batch_size = len(clean_batch)
        dtype = self.engine.bridge.dtype
        steps = self.config["latent_steps"]
        traces = [[] for _ in clean_batch]
        incoming = None
        for _ in range(self.config["recursive_rounds"]):
            for agent in self.agents:
                marker = "[[RECURSIVE]]" if incoming is not None else None
                chats = [messages(p, self.args.task, agent["data_access"], agent=agent["id"], incoming=marker, instruction=PLAN)
                         for p in clean_batch]
                slots = [{marker: incoming[i]} for i in range(batch_size)] if marker else [{} for _ in clean_batch]
                output = self.engine.features_batch(chats, slots, use_cache=True, need_logits=False)
                inner = self.blocks["inner"][agent["id"]]
                outer = self.blocks["outer"][agent["id"]]
                states = []
                for _ in range(steps):
                    latent = inner(output["last"].squeeze(1).to(dtype=dtype))
                    states.append(latent)
                    output = self.engine.step_batch(output["cache"], latent, need_logits=False)
                hidden = torch.stack(states, dim=1)  # [B, steps, width]
                incoming = outer(hidden.to(dtype=dtype))
                for i, p in enumerate(clean_batch):
                    sid = sample_key(p)
                    traces[i].append({"tool": "recursive_inner", "agent_id": agent["id"], "sample_id": sid, "positions": steps})
                    traces[i].append({"tool": "recursive_outer", "agent_id": agent["id"], "sample_id": sid, "positions": steps})
            final_hidden = hidden
        last = self.agents[-1]
        chats = [messages(p, self.args.task, last["data_access"], agent=last["id"], incoming="[[FINAL]]") for p in clean_batch]
        slots = [{"[[FINAL]]": final_hidden[i]} for i in range(batch_size)]
        output = self.engine.features_batch(chats, slots, use_cache=False, need_logits=True)
        path = getattr(self.args, "trace_events_path", None)
        if path:
            with Path(path).open("a") as handle:
                for trace in traces:
                    for item in trace:
                        handle.write(json.dumps(item) + "\n")
        return output["logits"], traces

    def _predict_interlat_batch(self, clean_batch):
        """Batched Interlat sender rollouts at inference_batch_size matching teacher_max_new_tokens."""
        max_plan = min(self.args.max_new_tokens, getattr(self.args, "teacher_max_new_tokens", None) or self.args.max_new_tokens)
        per_patient = [[] for _ in clean_batch]
        traces = [[] for _ in clean_batch]
        with torch.no_grad():
            for agent in self.agents:
                aid = agent["id"]
                chats = [messages(p, self.args.task, agent["data_access"], agent=aid, instruction=PLAN) for p in clean_batch]
                trajs = self.sender.generate_batch_trajectories(chats, max_tokens=max_plan)
                for i, (patient, traj) in enumerate(zip(clean_batch, trajs)):
                    per_patient[i].append(traj.detach())
                    traces[i].append({"tool": "interlat_send", "agent_id": aid,
                                      "sample_id": sample_key(patient), "source_sample_id": sample_key(patient),
                                      "positions": len(traj)})
        pairs = []
        for i, patient in enumerate(clean_batch):
            self.tools.begin(patient)
            output = self.tools.interlat_receive(patient, torch.cat(per_patient[i]))
            full_trace = traces[i] + list(self.tools.events)
            pairs.append((output["logits"][-1], full_trace))
        path = getattr(self.args, "trace_events_path", None)
        if path:
            with Path(path).open("a") as handle:
                for trace in traces:
                    for item in trace:
                        handle.write(json.dumps(item) + "\n")
        return pairs

    def predict_batch(self, batch):
        started = time.perf_counter()
        engines = [self.engine] + ([self.sender] if self.sender is not self.engine else []) + ([self.compressor] if self.compressor else [])
        before = [{k: v for k, v in e.usage.items()} for e in engines]
        rows = []
        clean_batch = [{k: v for k, v in patient.items() if k not in {"labels", "ground_truth", "label"}} for patient in batch]
        if self.method == "recursivemas" and len(clean_batch) > 1:
            batch_logits, batch_traces = self._predict_recursivemas_batch(clean_batch)
            pairs = [(batch_logits[i], batch_traces[i]) for i in range(len(clean_batch))]
        elif self.method == "interlat" and len(clean_batch) > 1:
            pairs = self._predict_interlat_batch(clean_batch)
        else:
            pairs = [self.predict_one(clean) for clean in clean_batch]
        for patient, (logits, trace) in zip(batch, pairs):
            probability = float(logits[[self.engine.no_id, self.engine.yes_id]].softmax(-1)[1])
            if not 0 <= probability <= 1:
                raise RuntimeError("Invalid baseline probability.")
            predictor = self.agents[-1]["id"] if self.method in {"latentmas", "recursivemas"} else "predictor"
            rows.append({"stay_id": str(patient["stay_id"]), "sample_id": sample_key(patient),
                         "prediction_hour": patient.get("prediction_hour"), "task": self.args.task,
                         "prediction_available": True, "agent_probabilities": {predictor: probability},
                         "predictions": {PROBABILITY_KEYS[self.args.task]: probability, LABEL_KEYS[self.args.task]: int(probability >= .5)},
                         "aggregation": "mean", "predictor_ids": [predictor], "predictor_weights": {predictor: 1.0},
                         "protocol": "clinical_latent_baselines_v1", "baseline_method": self.method, "traces": trace})
        self.last_batch_usage = {key: sum(e.usage[key] - old[key] for e, old in zip(engines, before)) for key in self.engine.usage}
        self.last_batch_seconds = time.perf_counter() - started
        return rows

BASELINE_TOOLS = METHOD_TOOLS


# Third party license notices for the adapter implementations above.
# Third party licenses for baseline_methods.py
# 
# Interlat: https://github.com/XiaoDu-flying/Interlat
# 
# Apache License
# Version 2.0, January 2004
# http://www.apache.org/licenses/
# 
# TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
# 1. Definitions.
# 
#    "License" shall mean the terms and conditions for use, reproduction,
#    and distribution as defined by Sections 1 through 9 of this document.
# 
#    "Licensor" shall mean the copyright owner or entity granting the License.
# 
#    "Legal Entity" shall mean the union of the acting entity and all
#    other entities that control, are controlled by, or are under common
#    control with that entity. For the purposes of this definition,
#    "control" means (i) the power, direct or indirect, to cause the
#    direction or management of such entity, whether by contract or
#    otherwise, or (ii) ownership of fifty percent (50%) or more of the
#    outstanding shares, or (iii) beneficial ownership of such entity.
# 
#    "You" (or "Your") shall mean an individual or Legal Entity
#    exercising permissions granted by this License.
# 
#    "Source" form shall mean the preferred form for making modifications,
#    including but not limited to software source code, documentation
#    source, and configuration files.
# 
#    "Object" form shall mean any form resulting from mechanical
#    transformation or translation of a Source form, including but
#    not limited to compiled object code, generated documentation,
#    and conversions to other media types.
# 
#    "Work" shall mean the work of authorship, whether in Source or
#    Object form, made available under the License, as indicated by a
#    copyright notice that is included in or attached to the work
#    (which shall not include works that are not contributed to the License).
# 
#    "Derivative Works" shall mean any work, whether in Source or Object
#    form, that is based upon (or derived from) the Work and for which the
#    editorial revisions, annotations, elaborations, or other modifications
#    represent, as a whole, an original work of authorship. For the purposes
#    of this License, Derivative Works shall not include works that remain
#    separable from, or merely link (or bind by name) to the interfaces of,
#    the Work and derivative works thereof.
# 
#    "Contribution" shall mean any work of authorship, including
#    the original version of the Work and any modifications or additions
#    to that Work or Derivative Works thereof, that is intentionally
#    submitted to Licensor for inclusion in the Work by the copyright owner
#    or by an individual or Legal Entity authorized to submit on behalf of
#    the copyright owner. For the purposes of this definition, "submitted"
#    means any form of electronic, verbal, or written communication sent
#    to the Licensor or its representatives, including but not limited to
#    communication on electronic mailing lists, source code control
#    systems, and issue tracking systems that are managed by, or on behalf
#    of, the Licensor for the purpose of discussing and improving the Work,
#    but excluding communication that is conspicuously marked or otherwise
#    designated in writing by the copyright owner as "Not a Contribution."
# 
#    "Contributor" shall mean Licensor and any individual or Legal Entity
#    on behalf of whom a Contribution has been received by Licensor and
#    subsequently incorporated within the Work.
# 
# 2. Grant of Copyright License. Subject to the terms and conditions of
#    this License, each Contributor hereby grants to You a perpetual,
#    worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#    copyright license to use, reproduce, modify, merge, publish,
#    distribute, sublicense, and/or sell copies of the Work, and to
#    permit persons to whom the Work is furnished to do so, subject to
#    the following conditions:
# 
#    The above copyright notice and this permission notice shall be
#    included in all copies or substantial portions of the Work.
# 
# 3. Grant of Patent License. Subject to the terms and conditions of
#    this License, each Contributor hereby grants to You a perpetual,
#    worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#    (except as stated in this section) patent license to make, have made,
#    use, offer to sell, sell, import, and otherwise transfer the Work,
#    where such license applies only to those patent claims licensable
#    by such Contributor that are necessarily infringed by their
#    Contribution(s) alone or by combination of their Contribution(s)
#    with the Work to which such Contribution(s) was submitted. If You
#    institute patent litigation against any entity (including a
#    cross-claim or counterclaim in a lawsuit) alleging that the Work
#    or a Contribution incorporated within the Work constitutes direct
#    or contributory patent infringement, then any patent licenses
#    granted to You under this License for that Work shall terminate
#    as of the date such litigation is filed.
# 
# 4. Redistribution. You may reproduce and distribute copies of the
#    Work or Derivative Works thereof in any medium, with or without
#    modifications, and in Source or Object form, provided that You
#    meet the following conditions:
# 
#    (a) You must give any other recipients of the Work or
#        Derivative Works a copy of this License; and
# 
#    (b) You must cause any modified files to carry prominent notices
#        stating that You changed the files; and
# 
#    (c) You must retain, in the Source form of any Derivative Works
#        that You distribute, all copyright, trademark, patent,
#        attribution and other notices from the Source form of the Work,
#        excluding those notices that do not pertain to any part of
#        the Derivative Works; and
# 
#    (d) If the Work includes a "NOTICE" text file as part of its
#        distribution, then any Derivative Works that You distribute must
#        include a readable copy of the attribution notices contained
#        within such NOTICE file, excluding those notices that do not
#        pertain to any part of the Derivative Works, in at least one
#        of the following places: within a NOTICE text file distributed
#        as part of the Derivative Works; within the Source form or
#        documentation, if provided along with the Derivative Works; or,
#        within a display generated by the Derivative Works, if and
#        wherever such third-party notices normally appear. The contents
#        of the NOTICE file are for informational purposes only and
#        do not modify the License. You may add Your own attribution
#        notices within Derivative Works that You distribute, alongside
#        or as an addendum to the NOTICE text from the Work, provided
#        that such additional attribution notices cannot be construed
#        as modifying the License.
# 
#    You may add Your own copyright notice to Your modifications and
#    may provide additional or different license terms and conditions
#    for use, reproduction, or distribution of Your modifications, or
#    for any such Derivative Works as a whole, provided Your use,
#    reproduction, and distribution of the Work otherwise complies with
#    the conditions stated in this License.
# 
# 5. Submission of Contributions. Unless You explicitly state otherwise,
#    any Contribution intentionally submitted for inclusion in the Work
#    by You to the Licensor shall be under the terms and conditions of
#    this License, without any additional terms or conditions.
#    Notwithstanding the above, nothing herein shall supersede or modify
#    the terms of any separate contributor license agreement you may have
#    executed with Licensor regarding such Contributions.
# 
# 6. Trademarks. This License does not grant permission to use the trade
#    names, trademarks, service marks, or product names of the Licensor,
#    except as required for reasonable and customary use in describing the
#    origin of the Work and reproducing the content of the NOTICE file.
# 
# 7. Disclaimer of Warranty. Unless required by applicable law or
#    agreed to in writing, Licensor provides the Work (and each
#    Contributor provides its Contributions) on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#    implied, including, without limitation, any warranties or conditions
#    of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#    PARTICULAR PURPOSE. You are solely responsible for determining the
#    appropriateness of using or redistributing the Work and assume any
#    risks associated with Your exercise of permissions under this License.
# 
# 8. Limitation of Liability. In no event and under no legal theory,
#    whether in tort (including negligence), contract, or otherwise,
#    unless required by applicable law (such as deliberate and grossly
#    negligent acts) or agreed to in writing, shall any Contributor be
#    liable to You for damages, including any direct, indirect, special,
#    incidental, or consequential damages of any character arising as a
#    result of this License or out of the use or inability to use the
#    Work (including but not limited to damages for loss of goodwill,
#    work stoppage, computer failure or malfunction, or any and all
#    other commercial damages or losses), even if such Contributor
#    has been advised of the possibility of such damages.
# 
# 9. Accepting Support, Warranty, Indemnity, or Other Liability
#    Obligations and/or Rights Consistent with this License. When
#    distributing the Work, you may choose to accept, for a fee or
#    otherwise, support, warranty, indemnity, or other liability
#    obligations and/or rights consistent with this License. However,
#    in accepting such obligations, You may act only on Your own behalf
#    and on Your sole responsibility, not on behalf of any other
#    Contributor, and only if You agree to indemnify, defend, and hold
#    each Contributor harmless for any liability incurred by, or claims
#    asserted against, such Contributor by reason of your accepting any
#    such warranty or additional liability.
# 
# END OF TERMS AND CONDITIONS
# 
# APPENDIX: How to apply the Apache License to your work.
# 
#    To apply the Apache License to your work, attach the following
#    boilerplate notice, with the fields enclosed by brackets "[]"
#    replaced with your own identifying information. (Don't include
#    the brackets!)  The text should be enclosed in the appropriate
#    comment syntax for the file format. We also recommend that a
#    file or class name and description of purpose be included on the
#    same "license" page as the copyright notice for easier
#    identification within third-party archives.
# 
# Copyright 2026 Interlat Contributors
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 
# RecursiveMAS: https://github.com/RecursiveMAS/RecursiveMAS
# 
# MIT License
# 
# Copyright (c) 2026 RecursiveMAS
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
