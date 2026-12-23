"""Session-scoped, read-only tasks with separate agent state."""

import asyncio

if __package__:
    from .agent import ask
    from .runtime import Runtime
else:
    from agent import ask
    from runtime import Runtime


class Jobs:
    def __init__(self):
        self.tasks = {}
        self.counter = 0

    async def close(self):
        for task in self.tasks.values():
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        self.tasks.clear()

    async def run(self, session, tools, question, model, log, provider):
        worker = Runtime(session.session, log)
        worker.background = True
        worker.workspace = session.workspace
        worker.repo = session.repo
        worker.catalog = session.catalog
        reads = [
            t
            for t in tools
            if t.name
            not in {
                "edit_file",
                "edit_files",
                "rollback",
                "create_issue",
                "repository_brief",
            }
        ]
        if worker.workspace:
            worker.auto_rag = session.auto_rag
        try:
            return await ask(worker, reads, question, model, log, provider=provider)
        except Exception as exc:
            return f"Background task stopped ({type(exc).__name__}).", True

    async def command(self, text, session, tools, model, log, provider):
        command, _, arg = text.partition(" ")
        if command == "/background":
            if not arg.strip() or arg.lstrip().startswith("/"):
                return "Use /background followed by a read-only question."
            if sum(not t.done() for t in self.tasks.values()) >= 3:
                return "Three jobs are running. Wait or cancel one."
            if len(self.tasks) >= 30:
                del self.tasks[next(k for k, v in self.tasks.items() if v.done())]
            self.counter += 1
            self.tasks[self.counter] = asyncio.create_task(
                self.run(session, tools, arg, model, log, provider)
            )
            return f"Started read-only task #{self.counter}."
        if command == "/tasks" or (command == "/status" and not arg):
            return (
                "\n".join(
                    f"#{key} {self.status(task)}" for key, task in self.tasks.items()
                )
                or "No tasks."
            )
        task = self.tasks.get(int(arg)) if arg.isdigit() else None
        if task is None:
            return "Unknown task. Use /tasks."
        if command == "/cancel" and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if command == "/results" and task.done() and not task.cancelled():
            return task.result()[0]
        return self.status(task)

    @staticmethod
    def status(task):
        if task.cancelled():
            return "cancelled"
        if not task.done():
            return "running"
        return "failed" if task.result()[1] else "completed"
