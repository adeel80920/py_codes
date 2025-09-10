"""
Simple Multi-Agent Chat System (Prototype)
File: multiagent_chat_system.py

Description:
A minimal console-based multi-agent prototype showing a Coordinator (Manager) that
orchestrates three worker agents to answer user questions. Features:
- Natural-language input via console
- Simple task analysis & decomposition
- Three worker agents: MathWorker, FactualWorker, and SynthesisWorker
- Structured memory backed by SQLite (persists Q/A pairs and notes)
- Traceable collaboration logs showing routing, agent outputs & merging
- Basic prioritization and error/fallback handling

How to run:
    python3 multiagent_chat_system.py

Example interactions are included at the bottom of the file.

This file uses only Python standard library (asyncio, sqlite3, re, json, time).
"""

import asyncio
import sqlite3
import re
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Tuple

DB_FILE = "memory.db"

# --------------------------
# Structured Memory Layer
# --------------------------
class Memory:
    def __init__(self, db_file: str = DB_FILE):
        self.conn = sqlite3.connect(db_file)
        self._ensure_tables()

    def _ensure_tables(self):
        c = self.conn.cursor()
        c.execute("""
        CREATE TABLE IF NOT EXISTS qa (
            id INTEGER PRIMARY KEY,
            question TEXT,
            answer TEXT,
            tags TEXT,
            timestamp TEXT
        )
        """)
        c.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY,
            key TEXT UNIQUE,
            value TEXT,
            timestamp TEXT
        )
        """)
        self.conn.commit()

    def add_qa(self, question: str, answer: str, tags: List[str] = None):
        tags_json = json.dumps(tags or [])
        ts = datetime.utcnow().isoformat()
        c = self.conn.cursor()
        c.execute("INSERT INTO qa (question,answer,tags,timestamp) VALUES (?,?,?,?)",
                  (question, answer, tags_json, ts))
        self.conn.commit()

    def search_qa(self, q: str, limit: int = 5) -> List[Dict[str, Any]]:
        # naive full-text like search using LIKE
        q_like = f"%{q}%"
        c = self.conn.cursor()
        c.execute("SELECT id,question,answer,tags,timestamp FROM qa WHERE question LIKE ? OR answer LIKE ? LIMIT ?",
                  (q_like, q_like, limit))
        rows = c.fetchall()
        res = []
        for r in rows:
            res.append({
                "id": r[0],
                "question": r[1],
                "answer": r[2],
                "tags": json.loads(r[3] or '[]'),
                "timestamp": r[4]
            })
        return res

    def get_note(self, key: str):
        c = self.conn.cursor()
        c.execute("SELECT value FROM notes WHERE key = ?", (key,))
        row = c.fetchone()
        return row[0] if row else None

    def set_note(self, key: str, value: str):
        ts = datetime.utcnow().isoformat()
        c = self.conn.cursor()
        c.execute("INSERT OR REPLACE INTO notes (key,value,timestamp) VALUES (?,?,?)", (key, value, ts))
        self.conn.commit()


# --------------------------
# Worker Agents
# --------------------------
class BaseWorker:
    def __init__(self, memory: Memory, logger):
        self.memory = memory
        self.logger = logger

    async def handle(self, task: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class MathWorker(BaseWorker):
    name = "MathWorker"

    async def handle(self, task: Dict[str, Any]) -> Dict[str, Any]:
        question = task.get("text", "")
        self.logger.trace(self.name, f"Received question: {question}")
        # Very simple arithmetic detection and evaluation
        expr = self.extract_expression(question)
        if expr:
            try:
                # safe eval: allow digits and + - * / ( ) . whitespace
                if re.fullmatch(r"[0-9\s\+\-\*\/\(\)\.]+", expr):
                    result = eval(expr)
                    answer = f"{expr} = {result}"
                    self.logger.trace(self.name, f"Computed: {answer}")
                    return {"worker": self.name, "answer": answer, "confidence": 0.95}
            except Exception as e:
                self.logger.trace(self.name, f"Error evaluating math: {e}")
                return {"worker": self.name, "error": str(e), "confidence": 0.0}

        return {"worker": self.name, "answer": None, "confidence": 0.0}

    def extract_expression(self, text: str) -> str:
        # naive extraction: find something that looks like a math expression
        m = re.search(r"([0-9\s\+\-\*\/\(\)\.]{3,})", text)
        return m.group(1).strip() if m else ""


class FactualWorker(BaseWorker):
    name = "FactualWorker"

    async def handle(self, task: Dict[str, Any]) -> Dict[str, Any]:
        text = task.get("text", "")
        self.logger.trace(self.name, f"Searching memory for: {text}")
        # First search memory
        hits = self.memory.search_qa(text, limit=3)
        if hits:
            best = hits[0]
            answer = f"(from memory) {best['answer']}"
            self.logger.trace(self.name, f"Found in memory: id={best['id']}")
            return {"worker": self.name, "answer": answer, "confidence": 0.8, "source": "memory", "matches": hits}

        # Fallback: attempt heuristic factual answer (simulated)
        # For prototype, produce plausible answer for known keywords
        if "capital of" in text.lower():
            country = text.lower().split("capital of")[-1].strip().rstrip('?')
            ans = f"The capital of {country.title()} is (simulated) ExampleCity."
            self.logger.trace(self.name, f"Simulated factual answer for {country}")
            return {"worker": self.name, "answer": ans, "confidence": 0.5, "source": "heuristic"}

        return {"worker": self.name, "answer": None, "confidence": 0.0}


class SynthesisWorker(BaseWorker):
    name = "SynthesisWorker"

    async def handle(self, task: Dict[str, Any]) -> Dict[str, Any]:
        parts = task.get("parts", [])
        self.logger.trace(self.name, f"Synthesizing {len(parts)} parts")
        # Merge parts into a single cohesive answer
        answers = [p.get("answer") for p in parts if p.get("answer")]
        if not answers:
            return {"worker": self.name, "answer": None, "confidence": 0.0}
        combined = " \n---\n ".join(answers)
        summary = f"Synthesis:\n{combined}\n\n(Agents contributed: {', '.join(set(p.get('worker') for p in parts))})"
        self.logger.trace(self.name, f"Produced synthesis of length {len(summary)}")
        return {"worker": self.name, "answer": summary, "confidence": 0.9}


# --------------------------
# Simple Logger / Trace
# --------------------------
class TraceLogger:
    def __init__(self):
        self.logs = []

    def trace(self, actor: str, message: str):
        ts = datetime.utcnow().isoformat()
        entry = {"ts": ts, "actor": actor, "message": message}
        self.logs.append(entry)
        print(f"[{ts}] {actor}: {message}")

    def get_logs(self):
        return self.logs


# --------------------------
# Coordinator / Manager
# --------------------------
class Coordinator:
    def __init__(self):
        self.memory = Memory()
        self.logger = TraceLogger()
        # instantiate workers
        self.math = MathWorker(self.memory, self.logger)
        self.factual = FactualWorker(self.memory, self.logger)
        self.synth = SynthesisWorker(self.memory, self.logger)
        self.context = {"history": []}

    async def handle_query(self, text: str) -> Dict[str, Any]:
        self.logger.trace("Coordinator", f"Received user query: {text}")
        # store context
        self.context['history'].append({'q': text, 'ts': datetime.utcnow().isoformat()})

        # Analyze complexity: check for math, factual, or open-ended
        tasks = self.decompose(text)
        self.logger.trace("Coordinator", f"Decomposed into tasks: {tasks}")

        # Dispatch tasks concurrently where possible
        worker_tasks = []
        for t in tasks:
            if t['type'] == 'math':
                worker_tasks.append(asyncio.create_task(self.math.handle(t)))
            elif t['type'] == 'factual':
                worker_tasks.append(asyncio.create_task(self.factual.handle(t)))
            elif t['type'] == 'synthesis':
                # synthesis depends on other parts; will run after others
                pass

        # gather results
        results = []
        if worker_tasks:
            done = await asyncio.gather(*worker_tasks)
            results.extend(done)

        # If synthesis required
        if any(t['type'] == 'synthesis' for t in tasks):
            synth_task = {"parts": results}
            synth_res = await self.synth.handle(synth_task)
            results.append(synth_res)

        # Fallback: if no worker produced answer, ask factual worker as fallback
        if not any(r.get('answer') for r in results):
            self.logger.trace("Coordinator", "No direct answers from workers; invoking factual worker as fallback")
            fallback = await self.factual.handle({'text': text})
            results.append(fallback)

        # pick best by confidence
        best = max(results, key=lambda r: r.get('confidence', 0.0)) if results else {"answer": "I don't know.", 'confidence':0.0}
        final_answer = best.get('answer') or "I don't have a confident answer."

        # Save to memory if reasonably confident
        if best.get('confidence', 0.0) >= 0.7:
            self.memory.add_qa(text, final_answer, tags=[t['type'] for t in tasks])
            self.logger.trace("Coordinator", "Saved Q/A to memory")

        # return structured response with trace
        response = {
            'query': text,
            'answer': final_answer,
            'details': results,
            'trace': self.logger.get_logs()
        }
        return response

    def decompose(self, text: str) -> List[Dict[str, Any]]:
        # naive decomposition heuristics
        low = text.lower()
        tasks = []
        # if arithmetic-like
        if re.search(r"[0-9]+\s*[\+\-\*\/]\s*[0-9]+", text):
            tasks.append({'type': 'math', 'text': text})
            # also synth to combine with factual parts if present
            tasks.append({'type': 'synthesis'})
            return tasks

        # if question words present -> factual
        if any(w in low for w in ["who", "what", "when", "where", "which", "how", "capital"]):
            tasks.append({'type': 'factual', 'text': text})
            tasks.append({'type': 'synthesis'})
            return tasks

        # default: open-ended synthesis
        tasks.append({'type': 'factual', 'text': text})
        tasks.append({'type': 'synthesis'})
        return tasks


# --------------------------
# Console interface
# --------------------------
async def repl():
    coord = Coordinator()
    print("\nSimple Multi-Agent Chat System Prototype")
    print("Type 'exit' to quit, 'memory' to show stored Q/A, 'clear' to clear memory.\n")
    loop = asyncio.get_event_loop()

    while True:
        text = input("You: ")
        if not text.strip():
            continue
        if text.strip().lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if text.strip().lower() == 'memory':
            hits = coord.memory.search_qa('', limit=100)
            print("Stored Q/A:\n")
            for h in hits:
                print(f"- [{h['id']}] {h['question']} -> {h['answer']} (tags={h['tags']})")
            continue
        if text.strip().lower() == 'clear':
            confirm = input("This will delete the memory DB file contents. Type 'yes' to confirm: ")
            if confirm.strip().lower() == 'yes':
                coord.memory.conn.close()
                import os
                os.remove(DB_FILE)
                coord.memory = Memory()
                print("Memory cleared.")
            continue

        # handle query
        start = time.time()
        resp = await coord.handle_query(text)
        elapsed = time.time() - start
        print("\n--- Assistant Response ---")
        print(resp['answer'])
        print(f"\n(response computed in {elapsed:.3f}s)")

        # show concise trace
        print("\n--- Trace (recent) ---")
        for entry in resp['trace'][-8:]:
            ts = entry['ts']
            actor = entry['actor']
            msg = entry['message']
            print(f"[{ts}] {actor}: {msg}")
        print('\n')


# --------------------------
# Example automated run (for demonstration / testing)
# --------------------------
async def demo():
    coord = Coordinator()
    queries = [
        "What is the capital of France?",
        "Calculate 12345 * 3",
        "Who is the current president of Exampleland?",
        "What's 12 + 30 and also tell me the capital of japan?"
    ]
    for q in queries:
        print(f"\n=== Query: {q}")
        resp = await coord.handle_query(q)
        print("Answer:")
        print(resp['answer'])
        print("--- last trace entries ---")
        for e in resp['trace'][-6:]:
            print(f"{e['actor']}: {e['message']}")


if __name__ == '__main__':
    try:
        asyncio.run(repl())
    except KeyboardInterrupt:
        print("\nInterrupted. Bye.")
