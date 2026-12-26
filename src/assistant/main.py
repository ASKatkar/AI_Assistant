"""Rich CLI entry point for the Personal AI Assistant."""

from __future__ import annotations

import argparse
import sys

import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from assistant.engine import AssistantEngine


console = Console()


def _cmd_init(engine: AssistantEngine) -> None:
    st = engine.status()
    idx = engine.index_documents(use_embeddings=True)
    console.print(
        Panel.fit(
            f"[bold green]Assistant initialized[/bold green]\n"
            f"DB: {engine.config.resolved_db_path}\n"
            f"Chat Model: {st['chat_model']} | Ollama Running: {st['ollama']['running']}\n"
            f"Indexed: {idx['indexed']} | Skipped: {idx['skipped']} | Errors: {len(idx['errors'])}",
            title="Personal AI Assistant",
        )
    )


def _cmd_chat(engine: AssistantEngine, offline: bool) -> None:
    if offline:
        engine.set_offline_mode(True)
    cid = engine.ensure_conversation(title="CLI Session")
    console.print(
        Panel.fit(
            "Type a message, or use `/offline`, `/online`, `/remember <text>`, `/forget <query>`, `/tasks`, `/index`, `/exit`.",
            title=f"Local Chat ({engine.config.ollama.chat_model})",
        )
    )

    while True:
        try:
            user_input = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            break
        if user_input == "/offline":
            engine.set_offline_mode(True)
            console.print("[yellow]Offline mode enabled (network blocked).[/yellow]")
            continue
        if user_input == "/online":
            engine.set_offline_mode(False)
            console.print("[green]Controlled online search enabled.[/green]")
            continue
        if user_input == "/index":
            res = engine.index_documents()
            console.print(f"[green]Index complete:[/green] {res}")
            continue
        if user_input.startswith("/remember "):
            fact = user_input[len("/remember ") :].strip()
            mem_id = engine.add_memory(fact)
            console.print(f"[green]Saved memory #{mem_id}:[/green] {fact}")
            continue
        if user_input.startswith("/forget "):
            q = user_input[len("/forget ") :].strip()
            pending = engine.request_forget(query=q)
            ans = console.input(f"[bold red]{pending['summary']}. Confirm [y/N]:[/bold red] ").strip().lower()
            if ans == "y":
                res = engine.confirm_action(pending["id"])
                console.print(f"[yellow]Deleted:[/yellow] {res['result']}")
            else:
                engine.reject_action(pending["id"])
                console.print("[dim]Cancelled.[/dim]")
            continue
        if user_input == "/tasks":
            _print_tasks(engine)
            continue

        # Normal chat flow
        prep = engine.prepare_context(user_input, conversation_id=cid, allow_web=False)
        allow_web = False
        if prep["sources"].get("web_notice") and not engine.config.privacy.offline_mode:
            ans = (
                console.input(
                    f"[yellow]{prep['sources']['web_notice']}[/yellow]\nAllow sanitized search? [y/N]: "
                )
                .strip()
                .lower()
            )
            allow_web = ans == "y"

        result = engine.chat(user_input, conversation_id=cid, allow_web=allow_web)
        console.print(Markdown(result["reply"]))
        if result["sources"]["local_files"]:
            console.print(f"[dim]Local sources: {', '.join(result['sources']['local_files'])}[/dim]")
        if result["sources"]["web_urls"]:
            urls = ", ".join(u["url"] for u in result["sources"]["web_urls"])
            console.print(f"[dim]Web sources: {urls}[/dim]")


def _print_tasks(engine: AssistantEngine) -> None:
    table = Table(title="Tasks & Habits")
    table.add_column("ID", style="cyan")
    table.add_column("Status")
    table.add_column("Prio")
    table.add_column("Title")
    table.add_column("Due")
    for t in engine.get_tasks():
        table.add_row(str(t["id"]), t["status"], str(t["priority"]), t["title"], t.get("due_date") or "-")
    console.print(table)


def cli_entry(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="assistant", description="Personal AI Assistant CLI")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize database and index local documents")

    p_chat = sub.add_parser("chat", help="Start interactive terminal chat")
    p_chat.add_argument("--offline", action="store_true", help="Force offline mode")

    p_serve = sub.add_parser("serve", help="Start FastAPI backend server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_idx = sub.add_parser("index", help="Index local notes and documents")
    p_idx.add_argument("--no-embed", action="store_true", help="Skip vector embeddings (FTS5 only)")

    p_mem = sub.add_parser("memory", help="Manage explicit memories")
    mem_sub = p_mem.add_subparsers(dest="mem_cmd", required=True)
    mem_sub.add_parser("list")
    p_mem_add = mem_sub.add_parser("add")
    p_mem_add.add_argument("content")
    p_mem_add.add_argument("--category", default="fact")
    p_mem_forget = mem_sub.add_parser("forget")
    p_mem_forget.add_argument("query")
    p_mem_forget.add_argument("--yes", action="store_true")

    p_task = sub.add_parser("task", help="Manage tasks")
    task_sub = p_task.add_subparsers(dest="task_cmd", required=True)
    task_sub.add_parser("list")
    p_task_add = task_sub.add_parser("add")
    p_task_add.add_argument("title")
    p_task_add.add_argument("--due", default=None)
    p_task_add.add_argument("--priority", type=int, default=2)
    p_task_done = task_sub.add_parser("done")
    p_task_done.add_argument("id", type=int)
    p_task_ics = task_sub.add_parser("export-ics", help="Export tasks and habits to an .ics calendar file")
    p_task_ics.add_argument("--out", default="personal_ai_schedule.ics")

    p_habit = sub.add_parser("habit", help="Manage daily/weekly habits")
    habit_sub = p_habit.add_subparsers(dest="habit_cmd", required=True)
    habit_sub.add_parser("list")
    p_habit_add = habit_sub.add_parser("add")
    p_habit_add.add_argument("title")
    p_habit_add.add_argument("--frequency", default="daily", choices=["daily", "weekly"])
    p_habit_chk = habit_sub.add_parser("checkin")
    p_habit_chk.add_argument("id", type=int)

    sub.add_parser("today", help="Show today's daily planner briefing")

    p_audit = sub.add_parser("audit", help="Show recent audit log events")
    p_audit.add_argument("--last", type=int, default=20)

    sub.add_parser("doctor", help="Check SQLite integrity, allowed roots, and Ollama models")

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run("assistant.api:app", host=args.host, port=args.port, reload=False)
        return 0

    engine = AssistantEngine(config_path=args.config)
    try:
        if args.command == "init":
            _cmd_init(engine)
        elif args.command == "chat":
            _cmd_chat(engine, offline=args.offline)
        elif args.command == "index":
            console.print(engine.index_documents(use_embeddings=not args.no_embed))
        elif args.command == "memory":
            if args.mem_cmd == "list":
                for m in engine.get_memories():
                    console.print(f"#{m['id']} [{m['category']}] {m['content']}")
            elif args.mem_cmd == "add":
                mid = engine.add_memory(args.content, category=args.category)
                console.print(f"Saved memory #{mid}")
            elif args.mem_cmd == "forget":
                pending = engine.request_forget(query=args.query)
                if args.yes or input(f"{pending['summary']} Confirm [y/N]: ").strip().lower() == "y":
                    console.print(engine.confirm_action(pending["id"]))
                else:
                    console.print(engine.reject_action(pending["id"]))
        elif args.command == "task":
            if args.task_cmd == "list":
                _print_tasks(engine)
            elif args.task_cmd == "add":
                tid = engine.add_task(args.title, due_date=args.due, priority=args.priority)
                console.print(f"Created task #{tid}")
            elif args.task_cmd == "done":
                engine.set_task_status(args.id, "done")
                console.print(f"Marked task #{args.id} done")
            elif args.task_cmd == "export-ics":
                from pathlib import Path

                out_path = Path(args.out)
                out_path.write_text(engine.export_ics(), encoding="utf-8")
                console.print(f"Exported calendar to {out_path.resolve()}")
        elif args.command == "habit":
            if args.habit_cmd == "list":
                for h in engine.get_habits():
                    state = "done" if h["done_today"] else "pending"
                    console.print(f"#{h['id']} [{h['frequency']}] {h['title']} ({state}, streak={h['streak']})")
            elif args.habit_cmd == "add":
                hid = engine.add_habit(args.title, frequency=args.frequency)
                console.print(f"Created habit #{hid}")
            elif args.habit_cmd == "checkin":
                updated = engine.checkin_habit(habit_id=args.id)
                console.print(f"Checked in #{updated['id']} {updated['title']} (streak={updated['streak']})")
        elif args.command == "today":
            console.print(Markdown(engine.get_daily_briefing()["markdown"]))
        elif args.command == "audit":
            for ev in engine.get_audit_logs(limit=args.last):
                console.print(f"[{ev['created_at']}] {ev['event_type']}: {ev['detail']} (approved={ev['approved']})")
        elif args.command == "doctor":
            diag = engine.doctor()
            db_info = diag["db"]
            oll = diag["ollama"]
            console.print(
                Panel.fit(
                    f"[bold cyan]DB Integrity:[/bold cyan] {db_info['integrity']} (context_version={db_info['context_version']})\n"
                    f"[bold cyan]Counts:[/bold cyan] {db_info['counts']}\n"
                    f"[bold cyan]Ollama Running:[/bold cyan] {oll['running']} | chat={oll['chat_model_ready']} | embed={oll['embed_model_ready']}\n"
                    f"[bold cyan]Loaded Models:[/bold cyan] {oll['loaded_models']}\n"
                    f"[bold cyan]Offline Mode:[/bold cyan] {diag['privacy']['offline_mode']} | Voice: {diag['voice']['enabled']} ({diag['voice']['model']})",
                    title="Assistant Doctor",
                )
            )
    finally:
        engine.close()

    return 0


if __name__ == "__main__":
    sys.exit(cli_entry())
