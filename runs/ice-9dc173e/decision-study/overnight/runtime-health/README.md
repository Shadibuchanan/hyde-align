# Qwen runtime watchdog

The hidden Windows process checks the core reader, its supplemental stage, and the local selector every 45 seconds. It exits after all three finish or at 16:04 UTC. The parent study monitors fresh-cohort work and the overall observation window separately.

The watchdog reads database counts and worker heartbeats. It verifies worker executable, working directory and script, and checks the model path and parent PID of each endpoint. Healthy workers keep their original PIDs. An absent worker resumes from its existing SQLite checkpoint. A live worker qualifies for recovery after 15 minutes without CPU activity, heartbeat or receipts, or 30 minutes without a heartbeat or receipt. CPU progress on its owned server counts as worker activity. Built-in request timeouts are six minutes. A worker holding its lock prevents a duplicate launch. Recovery verifies the frozen configuration and the SQLite checkpoint. Three restarts without new receipts trigger a blocker.

The [latest health snapshot](health.json) records worker and server PIDs, phase and checkpoint counts. [Events](events.jsonl) records material transitions and recoveries. [The recovery journal](journal.json) survives a watchdog restart. The watchdog and both workload processes use distinct locks. To resume the watchdog after a reboot, run `python -B -u watchdog.py` from this folder. Logs from recovered workers stay in this directory. The frozen experiments and their original logs remain in their own folders.

At startup an isolated fixture verified recovery of a missing worker, process identity and detection of a lock held by another worker. The retry limit also passed. A live check identified both original workers and their one endpoint in 0.072 seconds.
