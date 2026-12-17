"""
Phase 5 step 3, part 1: can Jarvis read sir's mail through the Mail app, and how fast?

READ-ONLY: this script only reads the sender, subject and date of messages in the inboxes of the
Mail app (AppleScript). It never reads a message body, never sends, deletes, moves or marks as read.
Sir reads mail in the Gmail and Outlook apps; Gmail is (probably) also set up in the Mail app, but
the Mail app only fetches new mail while it runs: so this also checks whether it is up to date.

Measured per run (REPEATS runs; the first one may include starting Mail.app and fetching mail):
  1. accounts and inboxes Mail knows, unread count per inbox, date of the newest message
  2. the newest LATEST unread messages (sender, subject, date)
  3. a search on the sender: messages from SEARCH (count + the newest 3)

Decision rule (agreed 17 Dec 2026, before the run):
  1. correct: the unread count and the newest messages match the Gmail app (after Mail had time to fetch)
  2. fast (warm median): unread + latest <= 2.0 s, search <= 3.0 s
  3. both -> build the mail tool on AppleScript; too slow -> we look at other ways first (no install yet)
Prediction: correct after Mail has fetched; unread + latest fast enough, the search slow on a big inbox.

Touches the real system: reads the Mail app (and starts it). ~1-3 min.
Usage:  python -u bench_mail.py | tee logs/bench_mail.txt
        python -u bench_mail.py boudt      (search for another sender; default below)
"""

import statistics
import subprocess
import sys
import time

# ============================================================ 0. Parameters
SEARCH = sys.argv[1] if len(sys.argv) > 1 else "kris"   # part of a sender's name or address
LATEST = 5
REPEATS = 3
MAX_LIST_S = 2.0
MAX_SEARCH_S = 3.0
TIMEOUT_S = 180
SUBJECT_CHARS = 60

# ============================================================ 1. AppleScript (read-only)
# Inboxes: every mailbox called INBOX/Inbox of every account. "contains" ignores upper/lower case.
INBOXES = '''
on inboxesOf(acc)
    tell application "Mail"
        set found to {}
        repeat with mb in mailboxes of acc
            if name of mb is in {"INBOX", "Inbox"} then set end of found to mb
        end repeat
        return found
    end tell
end inboxesOf
'''

OVERVIEW = INBOXES + f'''
set out to ""
tell application "Mail"
    repeat with acc in accounts
        set accName to name of acc
        repeat with ib in my inboxesOf(acc)
            set newest to "none"
            if (count of messages of ib) > 0 then set newest to ((date received of message 1 of ib) as «class isot» as string)
            set out to out & "INBOX" & tab & accName & tab & (unread count of ib) & tab & newest & linefeed
            set unreadMsgs to (messages of ib whose read status is false)
            set n to count of unreadMsgs
            if n > {LATEST} then set n to {LATEST}
            repeat with i from 1 to n
                set m to item i of unreadMsgs
                set out to out & "UNREAD" & tab & accName & tab & (sender of m) & tab & (subject of m) & tab ¬
                    & ((date received of m) as «class isot» as string) & linefeed
            end repeat
        end repeat
    end repeat
end tell
return out
'''


def search_script(text: str) -> str:
    text = text.replace("\\", "").replace('"', "")
    return INBOXES + f'''
set out to ""
tell application "Mail"
    repeat with acc in accounts
        repeat with ib in my inboxesOf(acc)
            set hits to (messages of ib whose sender contains "{text}")
            set n to count of hits
            set out to out & "HITS" & tab & (name of acc) & tab & n & linefeed
            if n > 3 then set n to 3
            repeat with i from 1 to n
                set m to item i of hits
                set out to out & "HIT" & tab & (sender of m) & tab & (subject of m) & tab ¬
                    & ((date received of m) as «class isot» as string) & linefeed
            end repeat
        end repeat
    end repeat
end tell
return out
'''


def run(script: str) -> tuple[float, list[list[str]]]:
    start = time.perf_counter()
    done = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=TIMEOUT_S)
    seconds = time.perf_counter() - start
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip()[:300])
    return seconds, [line.split("\t") for line in done.stdout.splitlines() if line.strip()]


def mail_running() -> bool:
    done = subprocess.run(["osascript", "-e", 'application "Mail" is running'], capture_output=True, text=True)
    return done.stdout.strip() == "true"


# ============================================================ 2. Main
def main() -> int:
    was_running = mail_running()
    print(f"Mail benchmark: Mail app was {'already' if was_running else 'NOT'} running; search '{SEARCH}'; "
          f"{REPEATS} runs\n")
    list_times, search_times = [], []
    rows = hits = []
    for n in range(REPEATS):
        try:
            seconds, rows = run(OVERVIEW)
            list_times.append(seconds)
            seconds, hits = run(search_script(SEARCH))
            search_times.append(seconds)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"ERROR in run {n + 1}: {error}")
            return 1
        print(f"  run {n + 1}: unread + latest {list_times[-1]:.2f} s, search {search_times[-1]:.2f} s")

    print("\nInboxes (unread, newest message received):")
    for row in rows:
        if row[0] == "INBOX":
            print(f"  {row[1]:<28} unread {row[2]:>5}   newest {row[3]}")
    print(f"\nNewest unread (max {LATEST} per inbox):")
    for row in rows:
        if row[0] == "UNREAD" and len(row) >= 5:
            print(f"  {row[4][:16]}  {row[2][:35]:<35} {row[3][:SUBJECT_CHARS]}")
    print(f"\nSearch '{SEARCH}':")
    for row in hits:
        if row[0] == "HITS":
            print(f"  {row[1]:<28} {row[2]} messages")
        elif row[0] == "HIT" and len(row) >= 4:
            print(f"    {row[3][:16]}  {row[1][:35]:<35} {row[2][:SUBJECT_CHARS]}")

    warm_list = statistics.median(list_times[1:] or list_times)
    warm_search = statistics.median(search_times[1:] or search_times)
    print(f"\nWarm median: unread + latest {warm_list:.2f} s (rule <= {MAX_LIST_S} s: "
          f"{'PASS' if warm_list <= MAX_LIST_S else 'FAIL'}), search {warm_search:.2f} s (rule <= {MAX_SEARCH_S} s: "
          f"{'PASS' if warm_search <= MAX_SEARCH_S else 'FAIL'})")
    print("Correct? Sir compares the unread count and the newest messages with the Gmail app.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
