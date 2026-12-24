# Agent progress

From the project directory, run `python3 -m dashboard.server` and open [the local dashboard](http://127.0.0.1:8873/). The server listens only on the loopback interface. Use `--port` to choose a different port.

The same server provides `/review` for the Duke–Texas Tech review, `/rim-demo` for the five-minute rim tracking demo, and `/annotate` for manual calibration. The review opens the latest possession run once the player comparison has been published. Before publication it opens the shot review. The review pages use the local reports under `runs/` and serve the video in chunks so you can seek in the browser.

The board refreshes every 2.5 seconds. Agents and the orchestrator update their own records in `dashboard/tasks/`. Each record contains a title, owner, status, progress in `detail`, and optional `result`, `blocker`, and `updated_at` fields. Write updates to a temporary sibling file and rename it over the task record so the dashboard always reads a complete JSON file.

Use one of `queued`, `running`, `blocked`, `review`, or `verified` for status. Set `show_on_board` to `false` to keep a record out of the agent progress view. Discuss manual review and video evidence with the orchestrator in chat.
