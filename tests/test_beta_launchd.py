"""Tests for the beta's launchd helpers: rotate_logs.sh and watchdog.sh.

Both scripts run for real, against logs in a temporary directory and
against tiny HTTP servers on loopback: one that answers /health, one that
accepts the connection and never answers (a hung backend). launchctl is a
fake on PATH that reports a pid and records every kickstart, so nothing is
loaded or restarted on the machine running the tests.
"""

from __future__ import annotations

import datetime
import gzip
import http.server
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
LAUNCHD = SCRIPTS / "launchd"
# The interpreter both plists run the scripts with: bash 3.2 on macOS, even
# where a newer bash comes first on PATH.
BASH = "/bin/bash"
MB = 1024 * 1024
HEALTH = 'INFO:     127.0.0.1:50000 - "GET /health HTTP/1.1" 200 OK\n'
OTHER = 'INFO:     127.0.0.1:50001 - "POST /generate HTTP/1.1" 200 OK\n'


class RotateLogsTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def rotate(self, *args):
        subprocess.run(
            [BASH, str(LAUNCHD / "rotate_logs.sh"), str(self.dir),
             "--max-mb", "1", *args],
            check=True, capture_output=True, text=True)

    def gz(self, name):
        with gzip.open(self.dir / name, "rt") as f:
            return f.read()

    def touch_days_ago(self, path, days):
        # From the epoch, not local wall time, which is an hour off across DST.
        when = datetime.datetime.fromtimestamp(time.time() - days * 86400)
        subprocess.run(["touch", "-t", when.strftime("%Y%m%d%H%M.%S"), str(path)],
                       check=True)

    def test_rotates_only_logs_over_the_limit_in_place(self):
        big, small = self.dir / "image-service.log", self.dir / "tunnel-service.log"
        small.write_text("small\n")
        # An append-mode writer, as launchd holds the log, keeps writing after
        # the truncate into the same file.
        with open(big, "a") as writer:
            writer.write("x" * (MB + 1))
            writer.flush()
            inode = os.stat(big).st_ino
            self.rotate()
            writer.write("after\n")
        self.assertEqual(big.read_text(), "after\n")
        self.assertEqual(os.stat(big).st_ino, inode)
        self.assertEqual(self.gz("image-service.log.1.gz"), "x" * (MB + 1))
        self.assertEqual(small.read_text(), "small\n")
        self.assertFalse((self.dir / "tunnel-service.log.1.gz").exists())

    def test_keeps_three_generations_newest_first(self):
        log = self.dir / "chat-service.log"
        for gen in "abcd":
            log.write_text(gen * (MB + 1))
            self.rotate("--keep", "3")
        self.assertEqual(self.gz("chat-service.log.1.gz")[0], "d")
        self.assertEqual(self.gz("chat-service.log.2.gz")[0], "c")
        self.assertEqual(self.gz("chat-service.log.3.gz")[0], "b")
        self.assertFalse((self.dir / "chat-service.log.4.gz").exists())

    def test_drop_health_filters_only_health_access_lines(self):
        log = self.dir / "text-service.log"
        n = MB // len(HEALTH) + 1
        log.write_text(HEALTH * n + OTHER + "Traceback: boom\n")
        self.rotate("--drop-health")
        self.assertEqual(self.gz("text-service.log.1.gz"), OTHER + "Traceback: boom\n")
        self.assertEqual(log.read_text(), "")

    def test_drop_health_with_nothing_left_still_rotates(self):
        log = self.dir / "voice-service.log"
        log.write_text(HEALTH * (MB // len(HEALTH) + 1))
        self.rotate("--drop-health")
        self.assertEqual(self.gz("voice-service.log.1.gz"), "")
        self.assertEqual(log.read_text(), "")

    def test_drop_health_keeps_failed_health_checks(self):
        failed = 'INFO:     127.0.0.1:50002 - "GET /health HTTP/1.1" 500 Internal Server Error\n'
        log = self.dir / "image-service.log"
        log.write_text(HEALTH * (MB // len(HEALTH) + 1) + failed + OTHER)
        self.rotate("--drop-health")
        self.assertEqual(self.gz("image-service.log.1.gz"), failed + OTHER)

    def test_rotates_a_log_whose_generation_is_older_than_max_days(self):
        log = self.dir / "chat-service.log"
        log.write_text("short\n")
        marker = self.dir / "chat-service.log.rotated-at"
        # First run only plants the marker; too small and too new to rotate.
        self.rotate()
        self.assertTrue(marker.exists())
        self.assertEqual(log.read_text(), "short\n")
        self.touch_days_ago(marker, 40)
        self.rotate()
        self.assertEqual(log.read_text(), "")
        self.assertEqual(self.gz("chat-service.log.1.gz"), "short\n")
        self.assertLess(time.time() - marker.stat().st_mtime, 5)

    def test_keeps_a_log_whose_generation_is_under_max_days(self):
        log = self.dir / "image-service.log"
        log.write_text("short\n")
        self.rotate()
        marker = self.dir / "image-service.log.rotated-at"
        self.touch_days_ago(marker, 10)
        self.rotate()
        self.assertEqual(log.read_text(), "short\n")
        self.assertFalse((self.dir / "image-service.log.1.gz").exists())

    def test_purges_a_generation_older_than_purge_days(self):
        log = self.dir / "voice-service.log"
        log.write_text("x" * (MB + 1))
        self.rotate()
        gz = self.dir / "voice-service.log.1.gz"
        self.assertTrue(gz.exists())
        self.touch_days_ago(gz, 100)
        log.write_text("tiny\n")
        self.rotate()
        self.assertFalse(gz.exists())
        self.assertEqual(log.read_text(), "tiny\n")

    def test_keeps_a_generation_under_purge_days(self):
        log = self.dir / "text-service.log"
        log.write_text("x" * (MB + 1))
        self.rotate()
        gz = self.dir / "text-service.log.1.gz"
        self.touch_days_ago(gz, 10)
        log.write_text("tiny\n")
        self.rotate()
        self.assertTrue(gz.exists())

    # The 90-day bound (api #161, miranote-web #13): a rotated generation is
    # dated from its oldest possible line, not from when it was rotated, and
    # is deleted at the last daily run before that line turns --purge-days
    # (90) old. Times are set with touch -t, which takes local time.
    def age_days(self, path):
        return (time.time() - path.stat().st_mtime) / 86400

    def test_a_generation_is_dated_from_its_oldest_line_not_its_rotation(self):
        log = self.dir / "chat-service.log"
        marker = self.dir / "chat-service.log.rotated-at"
        log.write_text("from 80 days ago on\n")
        self.rotate()  # first sight of a new log: plants the marker
        self.touch_days_ago(marker, 80)
        self.rotate()
        gz = self.dir / "chat-service.log.1.gz"
        self.assertEqual(self.gz("chat-service.log.1.gz"), "from 80 days ago on\n")
        self.assertAlmostEqual(self.age_days(gz), 80, delta=0.01)
        self.assertLess(self.age_days(marker), 0.01)

    def test_a_generation_whose_oldest_line_nears_purge_days_goes_in_the_same_run(self):
        log = self.dir / "chat-service.log"
        marker = self.dir / "chat-service.log.rotated-at"
        log.write_text("from 89 days ago on\n")
        self.rotate()
        self.touch_days_ago(marker, 89)
        self.rotate()
        self.assertEqual(log.read_text(), "")
        self.assertEqual(sorted(p.name for p in self.dir.glob("chat-service.log.*.gz")), [])

    def test_purges_at_the_last_daily_run_before_purge_days(self):
        log = self.dir / "voice-service.log"
        log.write_text("x" * (MB + 1))
        self.rotate()
        gz = self.dir / "voice-service.log.1.gz"
        # 87 days: two more daily runs before it turns 90.
        self.touch_days_ago(gz, 87)
        self.rotate()
        self.assertTrue(gz.exists())
        # 89 days and an hour: the next run, a day on, would find it past 90.
        self.touch_days_ago(gz, 89 + 1 / 24)
        self.rotate()
        self.assertFalse(gz.exists())

    def test_a_generation_older_than_its_log_file_is_purged_at_first_sight(self):
        # Rotated before this version from an earlier file of the same name:
        # nothing says how old its lines are.
        gz = self.dir / "text-service.log.1.gz"
        with gzip.open(gz, "wt") as f:
            f.write("old\n")
        self.touch_days_ago(gz, 10)
        (self.dir / "text-service.log").write_text("new\n")
        self.rotate()
        self.assertFalse(gz.exists())
        self.assertEqual((self.dir / "text-service.log").read_text(), "new\n")

    def test_purges_a_generation_whose_log_is_gone(self):
        # The hand-started servers' logs (chat.log, ...) may be deleted by
        # hand; their rotated copies still hold lines.
        gz = self.dir / "chat.log.1.gz"
        with gzip.open(gz, "wt") as f:
            f.write("old\n")
        self.touch_days_ago(gz, 100)
        self.rotate()
        self.assertFalse(gz.exists())

    @unittest.skipUnless(sys.platform == "darwin",
                         "needs touch -t to move a file's birth time back, as APFS does")
    def test_first_sight_dates_a_log_and_its_generations_from_its_birth(self):
        # The beta's logs on the first run after this version: never rotated,
        # written since the day each file was created.
        old, mid = self.dir / "tunnel-service.log", self.dir / "chat-service.log"
        old.write_text("since 92 days ago\n")
        mid.write_text("since 40 days ago\n")
        mid_gz = self.dir / "chat-service.log.1.gz"
        with gzip.open(mid_gz, "wt") as f:
            f.write("rotated by size before this version\n")
        self.touch_days_ago(old, 92)
        self.touch_days_ago(mid, 40)
        self.rotate()
        self.assertEqual(old.read_text(), "")
        self.assertEqual(sorted(p.name for p in self.dir.glob("tunnel-service.log.*.gz")), [])
        self.assertEqual(mid.read_text(), "")
        self.assertEqual(self.gz("chat-service.log.1.gz"), "since 40 days ago\n")
        self.assertAlmostEqual(self.age_days(self.dir / "chat-service.log.1.gz"), 40, delta=0.01)
        self.assertAlmostEqual(self.age_days(self.dir / "chat-service.log.2.gz"), 40, delta=0.01)

    def test_an_empty_log_is_not_rotated_by_age(self):
        log = self.dir / "watchdog.log"
        marker = self.dir / "watchdog.log.rotated-at"
        log.write_text("")
        self.rotate()
        self.touch_days_ago(marker, 40)
        self.rotate()
        self.assertFalse((self.dir / "watchdog.log.1.gz").exists())
        self.assertLess(self.age_days(marker), 0.01)

    def test_max_days_must_leave_purge_days_a_day(self):
        (self.dir / "chat-service.log").write_text("x\n")
        for args in (["--max-days", "89"], ["--max-days", "x"], ["--purge-days", "0"]):
            run = subprocess.run(
                [BASH, str(LAUNCHD / "rotate_logs.sh"), str(self.dir), *args],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, args)
        self.assertEqual((self.dir / "chat-service.log").read_text(), "x\n")

    def test_drop_health_keeps_the_lines_of_a_log_with_a_nul_byte(self):
        # A NUL near the start (a truncated log's hole begins there) makes
        # grep call the whole file binary and print "Binary file ...
        # matches" in place of its lines.
        log = self.dir / "image-service.log"
        log.write_text("\0" + OTHER + HEALTH * (MB // len(HEALTH) + 1))
        self.rotate("--drop-health")
        self.assertEqual(self.gz("image-service.log.1.gz"), "\0" + OTHER)


class LogWritersTest(unittest.TestCase):
    def test_hand_started_servers_append_to_their_logs(self):
        """rotate_logs.sh truncates every logs/beta/*.log in place. A server
        that opened its log without O_APPEND (sh's `>`) keeps writing at its
        old offset after the truncate, so the log turns into a hole of NULs
        as large as before, and every later rotation copies the hole."""
        plain = []
        for script in sorted(SCRIPTS.glob("*.sh")):
            for n, line in enumerate(script.read_text().splitlines(), 1):
                redirect = re.search(r'(>+)\s*"\$LOGS/[^"]+\.log"', line)
                if redirect and line.rstrip().endswith("&") and redirect.group(1) != ">>":
                    plain.append(f"{script.name}:{n}")
        self.assertEqual(plain, [])


class _Healthy(http.server.BaseHTTPRequestHandler):
    status = 200

    def do_GET(self):
        self.server.paths.append(self.path)
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def log_message(self, *args):
        pass


class _Failing(_Healthy):
    status = 500


def _healthy_server(handler=_Healthy):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.paths = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _hung_server():
    """Accepts, records the request line, never answers."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    lines, held = [], []

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            held.append(conn)
            lines.append(conn.recv(4096).split(b"\r\n")[0].decode())

    threading.Thread(target=serve, daemon=True).start()
    return sock, sock.getsockname()[1], lines, held


FAKE_LAUNCHCTL = """#!/bin/bash
# print DOMAIN/LABEL: loaded when $FAKE/LABEL.pid exists; prints its pid
# line unless the file is empty. kickstart -k DOMAIN/LABEL: recorded.
case "$1" in
  print)
    f="$FAKE/${2##*/}.pid"
    [ -f "$f" ] || exit 113
    echo "${2##*/} = {"
    [ -s "$f" ] && printf '\\tpid = %s\\n' "$(cat "$f")"
    echo "}" ;;
  kickstart) echo "$3" >>"$FAKE/kickstarts" ;;
  *) exit 64 ;;
esac
"""


class WatchdogTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.healthy, healthy_port = _healthy_server()
        self.addCleanup(self.healthy.server_close)
        self.addCleanup(self.healthy.shutdown)
        sock, hung_port, self.hung_lines, held = _hung_server()
        self.hung_port = hung_port
        self.addCleanup(lambda: [c.close() for c in held])
        self.addCleanup(sock.close)

        # The real script and helpers, with the service table pointed at
        # the two test servers.
        scripts = self.dir / "scripts"
        scripts.mkdir()
        shutil.copy(LAUNCHD / "watchdog.sh", scripts)
        table = (LAUNCHD / "beta_services.sh").read_text()
        table += (f'\nBETA_SERVICES=("text:t:main:app:{healthy_port}"'
                  f' "image:i:main:app:{hung_port}")\n')
        (scripts / "beta_services.sh").write_text(table)
        self.script = scripts / "watchdog.sh"

        self.fake = self.dir / "fake"
        self.fake.mkdir()
        launchctl = self.fake / "launchctl"
        launchctl.write_text(FAKE_LAUNCHCTL)
        launchctl.chmod(0o755)
        # A real, long-lived pid: ps reports its age for the grace period.
        for name in ("text", "image"):
            self.set_pid(name, str(os.getpid()))

    def set_pid(self, name, pid):
        (self.fake / f"ai.miranote.beta-{name}.pid").write_text(pid)

    def run_watchdog(self, *args, **extra_env):
        env = dict(os.environ, FAKE=str(self.fake),
                   PATH=f"{self.fake}:{os.environ['PATH']}", **extra_env)
        out = subprocess.run(
            [BASH, str(self.script), str(self.dir / "state"),
             "--timeout", "1", "--grace", "0", *args],
            check=True, capture_output=True, text=True, env=env)
        return out.stdout

    def kickstarts(self):
        f = self.fake / "kickstarts"
        return f.read_text().split() if f.exists() else []

    def test_restarts_a_hung_service_after_k_failures(self):
        out1 = self.run_watchdog("--fails", "3")
        out2 = self.run_watchdog("--fails", "3")
        self.assertEqual(self.kickstarts(), [])
        self.assertIn("image: /health failed", out1)
        self.assertIn("(2/3)", out2)
        out3 = self.run_watchdog("--fails", "3")
        self.assertIn("image: restarted ai.miranote.beta-image", out3)
        self.assertEqual(self.kickstarts(), [f"gui/{os.getuid()}/ai.miranote.beta-image"])
        self.assertNotIn("text", out1 + out2 + out3)
        # The count starts over after a restart.
        self.assertIn("(1/3)", self.run_watchdog("--fails", "3"))

    def test_caps_restarts_per_hour(self):
        for _ in range(3):
            out = self.run_watchdog("--fails", "1", "--max-per-hour", "2")
        self.assertEqual(len(self.kickstarts()), 2)
        self.assertIn("image: NOT restarting, already restarted 2 time(s)", out)

    def test_skips_a_service_inside_its_grace_period(self):
        out = self.run_watchdog("--fails", "1", "--grace", "3600")
        self.assertEqual(out, "")
        self.assertEqual(self.hung_lines, [])
        self.assertEqual(self.kickstarts(), [])

    def test_reads_the_process_age_in_every_ps_format(self):
        # ps etime is [[dd-]hh:]mm:ss with leading zeros, and "08" or "09"
        # read as octal is an error, which would skip the service silently.
        ps = self.fake / "ps"
        ps.write_text('#!/bin/bash\necho "$FAKE_ETIME"\n')
        ps.chmod(0o755)
        for etime, grace, checked in (("08-09:08:09", 3600, True),
                                      ("09:08", 600, False),
                                      ("09:08", 500, True)):
            with self.subTest(etime=etime, grace=grace):
                out = self.run_watchdog("--fails", "9", "--grace", str(grace),
                                        FAKE_ETIME=etime)
                self.assertEqual("image: /health failed" in out, checked, out)

    def test_skips_a_service_that_is_not_loaded_or_has_no_pid(self):
        (self.fake / "ai.miranote.beta-image.pid").unlink()
        self.assertEqual(self.run_watchdog("--fails", "1"), "")
        self.set_pid("image", "")
        self.assertEqual(self.run_watchdog("--fails", "1"), "")
        self.assertEqual(self.kickstarts(), [])

    def test_reports_recovery_and_resets_the_count(self):
        self.run_watchdog("--fails", "3")
        # image now points at the healthy server's port.
        table = self.script.parent / "beta_services.sh"
        port = self.healthy.server_address[1]
        table.write_text(table.read_text() + f'BETA_SERVICES=("image:i:main:app:{port}")\n')
        out = self.run_watchdog("--fails", "3")
        self.assertIn("image: /health answers again after 1 failed check(s)", out)
        self.assertFalse((self.dir / "state" / "image.fails").exists())

    def test_says_how_health_failed(self):
        failing, failing_port = _healthy_server(_Failing)
        self.addCleanup(failing.server_close)
        self.addCleanup(failing.shutdown)
        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        refused_port = free.getsockname()[1]
        free.close()
        table = self.script.parent / "beta_services.sh"
        table.write_text(table.read_text() + (
            f'BETA_SERVICES=("image:i:main:app:{self.hung_port}"'
            f' "chat:c:main:app:{refused_port}" "voice:v:main:app:{failing_port}")\n'))
        for name in ("chat", "voice"):
            self.set_pid(name, str(os.getpid()))
        out = self.run_watchdog("--fails", "3")
        self.assertRegex(out, r"image: /health failed on :\d+ \(1/3\), .*: no answer in 1s\n")
        self.assertRegex(out, r"chat: /health failed on :\d+ \(1/3\), .*: connection refused\n")
        self.assertRegex(out, r"voice: /health failed on :\d+ \(1/3\), .*: HTTP 500\n")

    def test_checks_an_extra_job_on_its_own_path(self):
        # accounts (BETA_WATCH_EXTRA) is checked on its JWKS, never /health,
        # which would query the database every run.
        table = self.script.parent / "beta_services.sh"
        port = self.healthy.server_address[1]
        table.write_text(table.read_text() + (
            f'BETA_SERVICES=()\n'
            f'BETA_WATCH_EXTRA=("accounts:{port}:/.well-known/jwks.json"'
            f' "spare:{self.hung_port}:/.well-known/jwks.json")\n'))
        for name in ("accounts", "spare"):
            self.set_pid(name, str(os.getpid()))
        out = self.run_watchdog("--fails", "1")
        self.assertEqual(self.healthy.paths, ["/.well-known/jwks.json"])
        self.assertEqual(self.hung_lines, ["GET /.well-known/jwks.json HTTP/1.1"])
        self.assertIn("spare: /.well-known/jwks.json failed on :", out)
        self.assertIn("spare: restarted ai.miranote.beta-spare", out)
        self.assertNotIn("accounts", out)

    def test_only_ever_calls_loopback_health(self):
        self.run_watchdog("--fails", "1")
        self.assertEqual(self.healthy.paths, ["/health"])
        self.assertEqual(self.hung_lines, ["GET /health HTTP/1.1"])


if __name__ == "__main__":
    unittest.main()
