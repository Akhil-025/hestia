"""Preflight checks and eligibility for the existing Hecate task board."""

def validate(tasks, limit):
    """Refuse a team plan that can't be carried out as written, before anything starts.

    Args:
        tasks (list): The tasks with ``id``, ``after``, ``optional`` and ``alternatives``.
        limit (int): The most tasks allowed.

    Raises:
        ValueError: For too many tasks, a double or missing ID, a link to nothing, or a cycle.
    """
    if len(tasks) > limit:
        raise ValueError(f"Plan exceeds the {limit} task limit")
    index = {}
    for task in tasks:
        if not task.id.strip() or task.id in index:
            raise ValueError(f"Missing or duplicate task ID {task.id!r}")
        if any(not group for group in task.alternatives):
            raise ValueError(f"Empty alternative group for {task.id}")
        index[task.id] = task
    seen = set()
    def visit(name, path):
        """Follow a task's links and notice when they lead back to it.

        Args:
            name (str): The task's ID.
            path (list[str]): The IDs that led here.

        Raises:
            ValueError: For a cycle or a link to nothing.
        """
        if name in path:
            raise ValueError("Dependency cycle " + " -> ".join(path + [name]))
        if name not in index:
            raise ValueError(f"Missing dependency {name} for {path[-1]}")
        if name in seen:
            return
        item = index[name]
        for link in item.after + item.optional + [x for group in item.alternatives for x in group]:
            visit(link, path + [name])
        seen.add(name)
    for key in index:
        visit(key, [])


def ready(task, run):
    """Whether a task may start.

    Args:
        task (Any): The task.
        run (Any): The run, whose ``get`` finds tasks by ID.

    Returns:
        tuple[str, str]: ``ready``, ``wait`` or ``blocked``, and why.
    """
    pending = {"held", "waiting", "working"}
    for key in task.after + task.optional:
        state = run.get(key).state
        if state in pending:
            return "wait", key
        if state != "done" and key in task.after:
            return "blocked", f"Required task {key} is {state}"
    for group in task.alternatives:
        states = {run.get(key).state for key in group}
        if "done" not in states:
            if states & pending:
                return "wait", ""
            return "blocked", "No successful alternative among " + ", ".join(group)
    return "ready", ""
