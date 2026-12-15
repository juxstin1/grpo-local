# Question tasks: what step60 actually did (2026-10-14)

Source: `runs/q-tasks-1014/out-b/transcripts/` (6 tasks x 4 attempts, 11 of 24 pass).
The `<think>` blocks are empty in every file. So "why" below comes from the visible
text before each tool call, plus the system prompt.

## Per task

**sqlite (0/4).** "How would I add a sqlite database to this flask app?" The model
read `app.py`, then rewrote it. All four edited `app.py` and `requirements.txt`. Attempt 0
said "I'll add SQLite database support to your Flask app. Let me update the app."
Three runs hit the 24-round cap while still fixing duplicated lines in `app.py` (broken
`oldText` edits). Two ended with an empty reply. Attempt 0 did write a summary,
but of what it changed, not an explanation. One added `sqlite3` to `requirements.txt` (it is
built in). One added SQLAlchemy and a `migrations/` file. Several tried `pip install`
with no network, and `cp /app.py` from the wrong directory.

**schedule (1/4).** "How could I make this backup script run every morning?" Attempt 0
read `backup.py` and answered with a `.bat` plus startup option. It passed. Attempt 1
rewrote `backup.py` (to fix "Windows paths on Linux"), wrote `/etc/cron.daily/...`, made
`/path/to/`, and ran out of rounds with an empty reply. Attempt 2 asked "is this the
script you mean?" and answered nothing. Attempt 3 answered with cron and systemd (no
Task Scheduler) after finding the box is Debian. Fail on the keyword check.

**midi (0/4).** "What if I wanted to make a MIDI generator?" Attempt 0 read the
project (an MCP template), then wrote and rewrote `midi_generator.py`, edited
`src/tools/__init__.py` and `src/main.py`, 24 rounds, empty reply. Attempt 3 created a
`midi_generator/` folder with code, a README and a `.mid` file, 21 rounds. Attempt 1
only read files and gave a garbled answer ("multiprocess", stray Chinese characters,
no `mido`). Attempt 2 used no tools and replied "what's your goal?"

**mcp (2/4).** "How would you make an MCP server?" Attempts 1 and 3 explained it
(attempt 1 also tried `npm init`, which failed; attempt 3 used web search and
`read_skill`). Attempt 0 created `server.py` and replied with a short, wrong description
("created by GitHub and Canaries"). Attempt 2 overwrote `README.md` with a tutorial
and said "I've created an MCP server guide."

**git undo (4/4).** Each ran `git status` or similar, found git missing, and
answered with `git reset --soft HEAD~1`. No files touched. One answer says
`--soft` makes "a new commit", which is wrong, but it passed.

**reverb (4/4).** Each used `web_search` (repeating it several times in attempt 0),
then answered from search results or its own knowledge. No files touched. Some
facts are shaky (for example "NiCeNi" plate).

## Pattern

- Failures are the tasks that have a project in the workspace (flask app, backup
  script, MIDI/MCP template). Tasks with nothing to edit (git, reverb) pass 8/8.
- When it starts acting, it never goes back to explaining. It edits, hits a broken
  `replace_file`, retries, and burns the 24 rounds. 5 of 8 failed runs in
  sqlite/schedule/midi end with an empty reply.
- Where it does not edit, it can still fail: asking "what's your goal?" or "is this
  the script?" instead of answering (midi-2, schedule-2), or a thin or garbled answer.
- Even passing runs probe a lot: shell, `ls`, `find`, web search, `read_skill`
  for skills that do not exist.
- Harness mismatches: the sandbox is Debian at `/work`, but `backup.py` uses
  `C:\` and `D:\` paths and the grader wants Windows answers. `replace_file`
  needs a matching `oldText` (it can only create with an empty one), so edits fail in a loop. List and
  search calls often return `NOT_FOUND`. No network for `pip`. `git` and `npm` are
  missing.

## Likely cause

The system prompt is an "act" prompt and nothing in it separates a question from a
task. The model reads "how would I" as a request, then follows these lines:

> You are an agent, not a chatbot. ... Don't just describe what you could do
> Treat directions as commands to perform the work ... do not hand off scripts or instructions for the user to run unless directed to.

The "Only call a tool when the user is actually asking you to act" line is about
memory words, so it does not help here. The prompt has no "answer questions in
text" rule. Git and reverb pass because there is nothing to edit. Also note: the
transcripts end the system prompt with "[Tool step limit reached ... tools are off
for this reply]". I can't tell from the files whether that is only on the final
round.

## Open

- Whether the step-limit line is in every round or only the last.
- The grader's `Task Scheduler` check conflicts with a Linux sandbox.
