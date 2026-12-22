# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a command narrowed first: the launcher of ``LocalSandbox``'s scripts.

    python3 -I confine.py RULES -- COMMAND [ARGUMENT]...

``RULES`` is JSON: ``read`` (the folders and files the command may read and execute), ``write``
(those it may also change) and ``memory_bytes`` (its address-space limit). The launcher limits its
own process, then replaces itself with the command, which keeps the limits, as its children do:

- Landlock (ABI 3 or later): nothing outside ``read``, ``write`` and checked grants can be opened or
  executed, and only what is under ``write`` can be changed. Landlock also keeps the command from
  reading other processes' memory or environment.
- A seccomp filter: ``socket`` fails with EACCES for every family but ``AF_UNIX``, and so do
  ``io_uring_setup`` and every call of another ABI (x86 or x32 on x86_64). Landlock's TCP rules are
  not used: in an OpenShell sandbox, OpenShell makes connections on the process's behalf, outside
  its Landlock domain, so they do not apply there.
- A fixed process group, no external signalling or Unix socket connections, limits on
  address space, CPU time and file size, and no core files.

It never runs the command unnarrowed: when a step fails it ends with exit code 125 (``FAILED``)
and says why on stderr. Standard library only: it runs as a script, outside the ``khai`` package.
"""

import ctypes
import errno
import json
import os
import platform
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

FAILED = 125
INPUT_PERMISSION_DENIED = "KHAI_INPUT_PERMISSION_DENIED"
# Landlock (linux/landlock.h); its calls have the same numbers on every architecture.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
READ = 1 | 4 | 8  # execute, read a file, read a folder
ON_FILE = 1 | 2 | 4 | 1 << 14 | 1 << 15  # the rights a rule on a file, not a folder, may hold
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
# Audit architecture, socket, setpgid/setsid, connect/bind/sendto/sendmsg/sendmmsg,
# kill/tkill/tgkill/rt_sigqueueinfo/rt_tgsigqueueinfo (asm/unistd.h).
ARCHITECTURES = {
    "x86_64": (0xC000003E, 41, (109, 112), (42, 49, 44, 46, 307), (62, 200, 234, 129, 297)),
    "aarch64": (0xC00000B7, 198, (154, 157), (203, 200, 206, 211, 269), (129, 130, 131, 138, 240)),
}
PIDFD_SEND_SIGNAL, IO_URING_SETUP = 424, 425
# Landlock doesn't mediate changing modes, ownership, timestamps or extended attributes.
# Deny these operations even on open fds, which could refer to a read-only grant.
METADATA_CALLS = {
    "x86_64": (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280),
    "aarch64": (5, 6, 7, 14, 15, 16, 52, 53, 54, 55, 88),
}
FCHMODAT2, SETXATTRAT, REMOVEXATTRAT = 452, 463, 466
SYSTEM_READ = ("/usr", "/bin", "/lib", "/lib64", "/etc", "/proc/self", "/dev/zero",
               "/dev/urandom", "/dev/random")
PATH = "/usr/local/bin:/usr/bin:/bin"
ALLOW, DENY = 0x7FFF0000, 0x00050000 | 13  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO with EACCES
AF_UNIX = 1
X32 = 0x40000000  # x32 calls are numbered from here


class _InputPermissionDenied(PermissionError):
    """Identify a denied grant by its position without exposing the host path."""

    def __init__(self, position: int) -> None:
        super().__init__(f"{INPUT_PERMISSION_DENIED} {position}")


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def supported() -> bool:
    """Require Landlock's truncate right and an architecture known to the seccomp filter."""
    return platform.machine() in ARCHITECTURES and landlock_abi() >= 3


def check_launcher(cgroup: Path | None = None) -> None:
    """Verify installation of the real filters in a disposable child, without owner or CV data."""
    if not supported() or not all(shutil.which(command, path=PATH) for command in ("bash", "python3")):
        raise OSError("Script confinement or an interpreter is unavailable")
    rules = {"read": SYSTEM_READ, "write": ["/dev/null"], "memory_bytes": 1 << 30}
    if cgroup is not None:
        rules["cgroup"] = str(cgroup)
    try:
        probe = subprocess.run(
            [sys.executable, "-I", __file__, json.dumps(rules), "--", "true"],
            env={"PATH": PATH}, timeout=5, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise OSError("Script confinement probe timed out") from None
    if probe.returncode:
        raise OSError("Script confinement probe failed")


def landlock_abi() -> int:
    """The Landlock ABI version the kernel offers; 0 without Landlock."""
    try:
        return _call(CREATE_RULESET, None, 0, CREATE_RULESET_VERSION)
    except OSError:
        return 0


def _limit(kind: int, value: int) -> None:
    _, hard = resource.getrlimit(kind)
    limit = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(kind, (limit, limit))


def narrow(
    read: list[str], write: list[str], memory_bytes: int,
    cpu_seconds: int = 600, file_bytes: int = 256 * 1024**2,
    grants: tuple[tuple[str, int, int, bool], ...] = (),
    require_read_only_mounts: bool = False,
) -> None:
    """Narrow this process, and every process it starts from now on, as the module says."""
    _limit(resource.RLIMIT_AS, memory_bytes)
    _limit(resource.RLIMIT_CPU, cpu_seconds)
    _limit(resource.RLIMIT_FSIZE, file_bytes)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if _prctl(PR_SET_NO_NEW_PRIVS, 1):
        raise OSError(ctypes.get_errno(), "no_new_privs could not be set")
    _landlock(read, write, grants, require_read_only_mounts)
    _filter_calls()


def _landlock(
    read: list[str], write: list[str], grants: tuple[tuple[str, int, int, bool], ...],
    require_read_only_mounts: bool,
) -> None:
    abi = landlock_abi()
    if abi < 3:
        raise OSError("the kernel has no Landlock ABI 3 or later")
    handled = (1 << 13) - 1  # ABI 1; later ABIs add rights
    for version, right in ((2, 1 << 13), (3, 1 << 14), (5, 1 << 15)):  # refer, truncate, ioctl_dev
        if abi >= version:
            handled |= right
    attributes = _RulesetAttr(handled)
    ruleset = _call(CREATE_RULESET, ctypes.byref(attributes), ctypes.sizeof(attributes), 0)
    try:
        for paths, rights in ((read, READ), (write, handled)):
            for path in paths:
                _allow(ruleset, path, rights)
        for position, (path, device, inode, writable) in enumerate(grants, start=1):
            fd = directory(Path(path))
            try:
                info = os.fstat(fd)
                if (info.st_dev, info.st_ino) != (device, inode):
                    raise OSError("The directory changed before launch")
                if require_read_only_mounts:
                    if writable or not os.fstatvfs(fd).f_flag & os.ST_RDONLY:
                        raise OSError("Expected a read-only input mount")
                    if not os.access(".", os.R_OK | os.X_OK, dir_fd=fd):
                        raise _InputPermissionDenied(position)
                rule = _PathBeneath(handled if writable else READ, fd)
                _call(ADD_RULE, ruleset, RULE_PATH_BENEATH, ctypes.byref(rule), 0)
            finally:
                os.close(fd)
        _call(RESTRICT_SELF, ruleset, 0)
    finally:
        os.close(ruleset)


def directory(path: Path) -> int:
    """Open an absolute directory component by component, refusing traversal and symbolic links."""
    if path.anchor != "/" or ".." in path.parts:
        raise OSError("Invalid directory grant")
    flags = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY
    fd = os.open("/", flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return os.dup(fd)
    finally:
        os.close(fd)


def _allow(ruleset: int, path: str, rights: int) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except FileNotFoundError:  # a folder this machine does not have
        return
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            rights &= ON_FILE
        _call(ADD_RULE, ruleset, RULE_PATH_BENEATH, ctypes.byref(_PathBeneath(rights, fd)), 0)
    finally:
        os.close(fd)


def _filter_calls() -> None:
    arch, socket_call, groups, connections, signals = ARCHITECTURES[platform.machine()]
    blocked = (
        IO_URING_SETUP, PIDFD_SEND_SIGNAL, *groups, *connections, *signals,
        FCHMODAT2, SETXATTRAT, REMOVEXATTRAT, *METADATA_CALLS[platform.machine()],
    )

    def op(code: int, k: int, jump_true: int = 0, jump_false: int = 0) -> bytes:
        return struct.pack("=HBBI", code, jump_true, jump_false, k)

    load, equal, at_least, give = 0x20, 0x15, 0x35, 0x06  # BPF_LD|W|ABS, JMP|JEQ|K, JMP|JGE|K, RET|K
    program = b"".join((
        op(load, 4),  # 0: the call's architecture
        op(equal, arch, 1, 0),  # 1: this machine's: to 3
        op(give, DENY),  # 2: another ABI's call
        op(load, 0),  # 3: the call's number
        op(at_least, X32, 0, 1), op(give, DENY),
        *(op(equal, call, len(blocked) - index + 3) for index, call in enumerate(blocked)),
        op(equal, socket_call, 0, 2),
        op(load, 16),  # socket family, the low half of the first argument
        op(equal, AF_UNIX, 0, 1),
        op(give, ALLOW),
        op(give, DENY),
    ))
    code = ctypes.create_string_buffer(program, len(program))
    filter_program = _Program(len(program) // 8, ctypes.cast(code, ctypes.c_void_p))
    if _prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(filter_program)):
        raise OSError(ctypes.get_errno(), "the seccomp filter could not be set")


def _prctl(option: int, *arguments: object) -> int:
    values = [ctypes.c_ulong(value) if isinstance(value, int) else value for value in arguments]
    return _libc().prctl(option, *values, *[ctypes.c_ulong(0)] * (4 - len(values)))


def _call(number: int, *arguments: object) -> int:
    values = [ctypes.c_long(value) if isinstance(value, int) else value for value in arguments]
    result = _libc().syscall(ctypes.c_long(number), *values)
    if result < 0:
        raise OSError(ctypes.get_errno(), f"system call {number} failed")
    return result


def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def environment(folder: Path) -> dict[str, str]:
    """An interpreter's full environment without credentials or inherited proxy settings."""
    return {
        "PATH": PATH, "HOME": str(folder), "TMPDIR": str(folder), "LANG": "C.UTF-8",
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }


def _live_member(pid: int, group: int) -> bool:
    fields = Path("/proc", str(pid), "stat").read_bytes().rsplit(b")", 1)[-1].split()
    if not fields:
        raise OSError("Cannot verify the process state")
    return fields[0] != b"Z" and os.getpgid(pid) == group


def _signal_member(pid: int, group: int) -> bool:
    """Prefer pidfd. OpenShell can reject both pidfds and signals to whole groups."""
    try:
        fd = os.pidfd_open(pid)
        try:
            if not _live_member(pid, group):
                return False
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EPERM):
            raise
        # Recheck the current group immediately before signalling a numeric PID.
        if not _live_member(pid, group):
            return False
        os.kill(pid, signal.SIGKILL)
    return True


def _kill_members(group: int) -> bool:
    """After sending any signal, always rescan for live members before reporting success."""
    found = False
    with os.scandir("/proc") as entries:
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                if os.getpgid(pid) == group and _signal_member(pid, group):
                    found = True
            except (ProcessLookupError, FileNotFoundError):
                continue
    return found


def terminate_group(group: int, timeout: float = 5.0) -> bool:
    """Stop a confined process group. A missing or failed observation cannot confirm cleanup."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass  # OpenShell may deny group signals but allow individual ones.
        except OSError:
            return False
        try:
            if not _kill_members(group):
                return True
        except OSError:
            return False
        time.sleep(0.025)
    return False


def _supervise() -> None:
    """For an SDK launch, keep a trusted parent until all members of the command group have exited."""
    os.environ.clear()
    os.environ.update(environment(Path.cwd()))
    child = os.fork()
    if child == 0:
        os.setsid()
        return  # Only this process proceeds to narrow and exec.
    status = None
    try:
        # Keep the exited leader as a zombie until cleanup so its group ID cannot be reused.
        os.waitid(os.P_PID, child, os.WEXITED | os.WNOWAIT)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EPERM, errno.EINVAL):
            raise
        _, status = os.waitpid(child, 0)
    confirmed = terminate_group(child)
    if status is None:
        _, status = os.waitpid(child, 0)
    if not confirmed:
        sys.exit(FAILED)
    code = os.waitstatus_to_exitcode(status)
    sys.exit(code if code >= 0 else 128 - code)


def main(argv: list[str]) -> None:
    """Confine and execute the supplied argv, optionally supervising the child on a remote host."""
    if len(argv) < 4 or argv[2] != "--":
        print("usage: confine.py RULES -- COMMAND [ARGUMENT]...", file=sys.stderr)
        sys.exit(2)
    try:
        rules = json.loads(argv[1])
        if rules.pop("supervise", False):
            _supervise()
            if "snapshot_inputs" in rules:
                # The worker has freshly staged private copies outside the writable tree.
                # Keep mounted host grants on their separate, stricter mount-validation path.
                count = rules.pop("snapshot_inputs")
                work = Path.cwd()
                if (
                    type(count) is not int or not 0 <= count <= 8 or "grants" in rules
                    or work.name != "work" or rules["write"] != [str(work), "/dev/null"]
                ):
                    raise ValueError("Invalid worker snapshot inputs")
                inputs = [str(work.parent / "inputs" / str(i)) for i in range(count)]
                for path in inputs:
                    os.close(directory(Path(path)))
                rules["read"].extend(inputs)
                os.environ["KHAI_INPUTS_JSON"] = json.dumps(inputs)
            elif grants := rules.get("grants"):
                # The supervisor cleared all inherited environment variables before forking.
                rules["require_read_only_mounts"] = True
                os.environ["KHAI_INPUTS_JSON"] = json.dumps([path for path, _, _, _ in grants])
        if "cgroup" in rules:
            (Path(rules.pop("cgroup")) / "cgroup.procs").write_text("0")
        narrow(**rules)
    except _InputPermissionDenied as error:
        print(error, file=sys.stderr)
        sys.exit(FAILED)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"The script was not run: it could not be narrowed ({error})", file=sys.stderr)
        sys.exit(FAILED)
    try:
        os.execvp(argv[3], argv[3:])
    except OSError as error:
        print(f"The script was not run: {argv[3]} could not start ({error})", file=sys.stderr)
        sys.exit(FAILED)


if __name__ == "__main__":
    main(sys.argv)
