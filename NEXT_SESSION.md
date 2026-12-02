# Next session: start here

1. Read `LEDGER.md` (public lineage, newest at bottom) — it is the primary record.
2. Then read the private merge-status writeup (newest-vs-older, staged-vs-merged, unstaged ideas, rejected list):
   https://github.com/doishy-doish/mass-spec-writeups/blob/main/MERGE_STATUS.md
   (private: owner/collaborators only; if you cannot open it, ask the user — do NOT go around it.)
3. Deep dives live in the user's `scratch/` (private working notes, never in this repo):
   `scratch/mass-spec/MERGE_STATUS.md` is the working copy of (2); `CURRENT_TASK.md` heads are the run log; `DORMANT.md` the staged-but-unbuilt inventory; `tools/PRE_SEND.md` the send gates.

Rules for that private repo: READ-ONLY. Never push code there, never add workflows/automation (Actions stays disabled), never `{import:...}` it or reference it from any generator or workflow. It is a notebook, not a dependency.
