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

from backbones import generate_response, generate_yes_no_probability, is_oom_error
from data_utils import EHR_VARIABLES, MODALITIES, get_modality_view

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
    "los": "Will this patient's length of stay in the ICU exceed 7 days?",
}
MODALITY_NAMES = {"ehr": "Electronic health records", "cxr": "Chest X-ray", "rr": "Radiology reports", "ps": "Patient summary"}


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
        names = {"ps": "Patient Summary", "rr": "Radiology Reports", "ehr": "Electronic Health Records"}
        for mod in ("ps", "rr", "cxr", "ehr"):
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
        menu = {k: {field: v[field] for field in ("description", "arguments", "target_required")}
                for k, v in self.available_actions(state, agent_id).items()}
        images, clinical = self.clinical_context(state, agent_id)
        parts = ["Task: " + TASKS[self.args.task], "Your agent ID: " + agent_id,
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
            instruction = "Task: " + TASKS[self.args.task] + "\nMake a concise assessment in 2 to 4 sentences.\nAssessment:"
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
                task = "Task: " + TASKS[self.args.task] + "\n"
                if tool == "predict":
                    question = TASKS[self.args.task]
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
            content.append({"type": "text", "text":
                "You are an expert ICU risk prediction model. This patient was just admitted.\n\n"})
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

