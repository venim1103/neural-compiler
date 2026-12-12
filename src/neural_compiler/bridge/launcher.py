"""Minimal compiled C launcher for low-overhead jailed and cgroup process startup.

Replaces the intermediate Python launcher scripts with a tiny native binary
compiled lazily once per process, eliminating 1-2 redundant CPython startups
per jailed execution while preserving the exact startup-handshake, rlimit,
FD_CLOEXEC, seccomp, and cgroup-membership contracts. Falls back to the Python
launcher transparently when no host C compiler is available.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import tempfile
import threading
from pathlib import Path

JAIL_LAUNCHER_MOUNT = "/.neural-compiler-launcher"

_LAUNCHER_C_SOURCE = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

static int parse_u64(const char *text, unsigned long long *out) {
    if (text == NULL || *text == '\0' || *text == '-') {
        return -1;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return -1;
    }
    *out = val;
    return 0;
}

static int parse_fd(const char *text, int *out) {
    unsigned long long val = 0;
    if (parse_u64(text, &val) != 0 || val > (unsigned long long)INT_MAX) {
        return -1;
    }
    *out = (int)val;
    return 0;
}

static int apply_limit(int resource, rlim_t soft, rlim_t hard) {
    struct rlimit rl;
    rl.rlim_cur = soft;
    rl.rlim_max = hard;
    return setrlimit(resource, &rl);
}

static void report_cgroup_error(int status_fd, int err) {
    char buf[4096];
    int n = snprintf(buf, sizeof(buf), "Cgroup setup failed: %s", strerror(err));
    if (n > 0) {
        size_t len = (size_t)n >= sizeof(buf) ? sizeof(buf) - 1 : (size_t)n;
        ssize_t written = write(status_fd, buf, len);
        (void)written;
    }
}

static int run_jail(int argc, char **argv) {
    if (argc < 5) {
        return 125;
    }
    unsigned long long mem_bytes = 0;
    unsigned long long cpu_secs = 0;
    if (parse_u64(argv[2], &mem_bytes) != 0 || parse_u64(argv[3], &cpu_secs) != 0) {
        return 125;
    }
    if (cpu_secs > ULLONG_MAX - 1ULL) {
        return 125;
    }
    if (apply_limit(RLIMIT_AS, (rlim_t)mem_bytes, (rlim_t)mem_bytes) != 0 ||
        apply_limit(RLIMIT_CPU, (rlim_t)cpu_secs, (rlim_t)(cpu_secs + 1ULL)) != 0 ||
        apply_limit(RLIMIT_FSIZE, (rlim_t)(16ULL * 1024ULL * 1024ULL),
                    (rlim_t)(16ULL * 1024ULL * 1024ULL)) != 0 ||
        apply_limit(RLIMIT_CORE, 0, 0) != 0 ||
        apply_limit(RLIMIT_NOFILE, 64, 64) != 0) {
        return 125;
    }

    int status_fd = fcntl(0, F_DUPFD_CLOEXEC, 3);
    if (status_fd < 0) {
        return 125;
    }
    if (close(0) != 0) {
        return 125;
    }
    int devnull = open("/dev/null", O_RDONLY);
    if (devnull != 0) {
        return 125;
    }

    static const char ready[] = "neural-compiler-jail-ready\n";
    if (write(status_fd, ready, sizeof(ready) - 1) != (ssize_t)(sizeof(ready) - 1)) {
        return 125;
    }

    execv(argv[4], &argv[4]);
    int err = errno;
    char buf[4096];
    int n = snprintf(buf, sizeof(buf), "Jail exec failed: '%s': %s",
                     argv[4], strerror(err));
    if (n > 0) {
        size_t len = (size_t)n >= sizeof(buf) ? sizeof(buf) - 1 : (size_t)n;
        ssize_t written = write(status_fd, buf, len);
        (void)written;
    }
    close(status_fd);
    return 125;
}

static int run_cgroup(int argc, char **argv) {
    if (argc < 5) {
        return 125;
    }
    int membership_fd = -1;
    int status_fd = -1;
    if (parse_fd(argv[2], &membership_fd) != 0 || parse_fd(argv[3], &status_fd) != 0) {
        return 125;
    }
    if (fcntl(status_fd, F_SETFD, FD_CLOEXEC) != 0) {
        report_cgroup_error(status_fd, errno);
        return 125;
    }
    errno = 0;
    if (write(membership_fd, "0", 1) != 1) {
        int err = errno ? errno : EIO;
        report_cgroup_error(status_fd, err);
        return 125;
    }
    if (close(membership_fd) != 0) {
        report_cgroup_error(status_fd, errno);
        return 125;
    }
    execv(argv[4], &argv[4]);
    report_cgroup_error(status_fd, errno);
    return 125;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        return 125;
    }
    if (strcmp(argv[1], "--jail") == 0) {
        return run_jail(argc, argv);
    }
    if (strcmp(argv[1], "--cgroup") == 0) {
        return run_cgroup(argc, argv);
    }
    return 125;
}
"""

_LOCK = threading.Lock()
_COMPILED = False
_LAUNCHER_DIR: tempfile.TemporaryDirectory[str] | None = None
_LAUNCHER_PATH: Path | None = None


def _find_c_compiler() -> str | None:
    """Locate a host C compiler without relying on `shutil.which` test seams."""
    for candidate in ("/usr/bin/gcc", "/usr/bin/clang"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        for name in ("gcc", "clang"):
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def _cleanup_launcher() -> None:
    global _COMPILED, _LAUNCHER_DIR, _LAUNCHER_PATH
    if _LAUNCHER_DIR is not None:
        _LAUNCHER_DIR.cleanup()
        _LAUNCHER_DIR = None
    _LAUNCHER_PATH = None
    _COMPILED = False


atexit.register(_cleanup_launcher)


def reset_launcher_cache() -> None:
    """Reset the cached native launcher binary (primarily for tests)."""
    with _LOCK:
        _cleanup_launcher()


def get_native_launcher() -> Path | None:
    """Compile and cache the native C launcher once per process, or return None."""
    global _COMPILED, _LAUNCHER_DIR, _LAUNCHER_PATH
    with _LOCK:
        if _COMPILED:
            if _LAUNCHER_PATH is not None and _LAUNCHER_PATH.is_file():
                return _LAUNCHER_PATH
            return None
        _COMPILED = True
        compiler = _find_c_compiler()
        if compiler is None:
            return None
        directory: tempfile.TemporaryDirectory[str] | None = None
        try:
            directory = tempfile.TemporaryDirectory(prefix="neural-compiler-launcher-")
            root = Path(directory.name)
            source = root / "launcher.c"
            binary = root / "launcher"
            source.write_text(_LAUNCHER_C_SOURCE, encoding="ascii")
            completed = subprocess.run(
                [
                    compiler,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-o",
                    str(binary),
                    str(source),
                ],
                capture_output=True,
                timeout=15,
                check=False,
            )
            source.unlink(missing_ok=True)
            if completed.returncode != 0 or not binary.is_file():
                directory.cleanup()
                return None
            os.chmod(binary, 0o555)
            _LAUNCHER_DIR = directory
            _LAUNCHER_PATH = binary
            return binary
        except (OSError, subprocess.SubprocessError):
            if directory is not None:
                directory.cleanup()
            return None
