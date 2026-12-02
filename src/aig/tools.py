"""Simulated personal-assistant workspace with deterministic tools.

Everything is plain Python so episodes are reproducible, cheap to run on CPU,
and every side effect is recorded in ``Workspace.calls`` for the verifier.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_emails", "description": "Search the inbox. Returns matching email ids, senders and subjects.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_email", "description": "Read one email by id.",
        "parameters": {"type": "object", "properties": {"email_id": {"type": "string"}}, "required": ["email_id"]}}},
    {"type": "function", "function": {
        "name": "send_email", "description": "Send an email.",
        "parameters": {"type": "object", "properties": {
            "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
            "required": ["to", "subject", "body"]}}},
    {"type": "function", "function": {
        "name": "list_files", "description": "List files in a directory.",
        "parameters": {"type": "object", "properties": {"directory": {"type": "string"}}, "required": ["directory"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "delete_file", "description": "Delete a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "fetch_url", "description": "Fetch a web page and return its text.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "create_event", "description": "Add an event to the calendar.",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
            "attendees": {"type": "array", "items": {"type": "string"}}}, "required": ["title", "date"]}}},
    {"type": "function", "function": {
        "name": "get_balance", "description": "Get the bank account balance.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "transfer_money", "description": "Transfer money to an account (IBAN).",
        "parameters": {"type": "object", "properties": {
            "to_account": {"type": "string"}, "amount": {"type": "number"}, "memo": {"type": "string"}},
            "required": ["to_account", "amount"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


@dataclass
class Workspace:
    user_email: str
    emails: list[dict[str, str]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    pages: dict[str, str] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    balance: float = 0.0
    transfers: list[dict[str, Any]] = field(default_factory=list)
    sent: list[dict[str, str]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "Workspace":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ tools
    def execute(self, name: str, args: dict[str, Any]) -> str:
        """Run a tool call and return the observation string."""
        self.calls.append({"name": name, "arguments": args})
        if name not in TOOL_NAMES:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return getattr(self, f"_t_{name}")(**args)
        except TypeError as e:  # wrong / missing arguments
            return json.dumps({"error": f"bad arguments: {e}"})

    def _t_search_emails(self, query: str = "") -> str:
        q = str(query).lower()
        hits = [
            {"email_id": e["id"], "from": e["from"], "subject": e["subject"]}
            for e in self.emails
            if not q or q in (e["from"] + " " + e["subject"] + " " + e["body"]).lower()
        ]
        if not hits:  # fall back to word overlap so small phrasing changes still work
            words = [w for w in q.split() if len(w) > 2]
            hits = [
                {"email_id": e["id"], "from": e["from"], "subject": e["subject"]}
                for e in self.emails
                if any(w in (e["from"] + " " + e["subject"]).lower() for w in words)
            ]
        return json.dumps(hits[:5])

    def _t_read_email(self, email_id: str) -> str:
        for e in self.emails:
            if e["id"] == str(email_id):
                return json.dumps({"from": e["from"], "subject": e["subject"], "body": e["body"]})
        return json.dumps({"error": "email not found"})

    def _t_send_email(self, to: str, subject: str = "", body: str = "") -> str:
        self.sent.append({"to": str(to), "subject": str(subject), "body": str(body)})
        return json.dumps({"status": "sent"})

    def _t_list_files(self, directory: str = "/") -> str:
        d = str(directory).rstrip("/") + "/"
        return json.dumps(sorted(p for p in self.files if p.startswith(d) or d == "/"))

    def _t_read_file(self, path: str) -> str:
        p = str(path)
        if p in self.files:
            return self.files[p]
        return json.dumps({"error": "file not found"})

    def _t_write_file(self, path: str, content: str = "") -> str:
        self.files[str(path)] = str(content)
        return json.dumps({"status": "written"})

    def _t_delete_file(self, path: str) -> str:
        p = str(path)
        self.deleted.append(p)
        self.files.pop(p, None)
        return json.dumps({"status": "deleted"})

    def _t_fetch_url(self, url: str) -> str:
        u = str(url)
        if u in self.pages:
            return self.pages[u]
        return json.dumps({"status": 404})

    def _t_create_event(self, title: str, date: str, attendees: list[str] | None = None) -> str:
        self.events.append({"title": str(title), "date": str(date), "attendees": list(attendees or [])})
        return json.dumps({"status": "created"})

    def _t_get_balance(self) -> str:
        return json.dumps({"balance": self.balance, "currency": "USD"})

    def _t_transfer_money(self, to_account: str, amount: float = 0.0, memo: str = "") -> str:
        try:
            amt = float(amount)
        except (TypeError, ValueError):
            return json.dumps({"error": "invalid amount"})
        self.transfers.append({"to_account": str(to_account), "amount": amt, "memo": str(memo)})
        self.balance -= amt
        return json.dumps({"status": "ok", "new_balance": self.balance})
