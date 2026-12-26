# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a command narrowed first: the launcher of agents' scripts, in place (``LocalSandbox``) and in their
OpenShell sandboxes (``OpenShellSandbox``).

    python3 -I confine.py RULES -- COMMAND [ARGUMENT]...

``RULES`` is JSON: ``read`` (the folders and files the command may read and execute), ``closed`` (the
folders and files in those that it may only list), ``write`` (those it may also change) and
``memory_bytes`` (its address-space limit, or null for none). The launcher limits its own process, then
starts the command, which has the same limits, as its children do:

- Landlock (Linux 5.13 or later): nothing outside ``read`` and ``write`` can be opened, listed or
  executed, and only what is under ``write`` can be changed. Landlock also keeps the command from
  reading other processes' memory or environment. What is ``closed`` need not exist yet. Something
  new beside it, made after the command has started, is closed to that command too.
- A seccomp filter: ``socket`` fails with EACCES for every family but ``AF_UNIX``, and so do
  ``io_uring_setup`` and every call of another ABI (x86 or x32 on x86_64). Landlock's TCP rules are
  not used: in an OpenShell sandbox, OpenShell makes connections on the process's behalf, outside
  its Landlock domain, so they do not apply there.
- ``RLIMIT_AS`` at ``memory_bytes``, and no core files.

It never runs the command unnarrowed: when a step fails it ends with exit code 125 (``FAILED``)
and says why on stderr.

It ends when the command ends, with the same exit code (128 and the number of the signal that ended it).
Before that it ends all that the command has left running, also a program that has left the command's session.
So nothing goes on in the background, where nobody counts its time. SIGTERM asks it to end the command now,
and all of that.

Standard library only: it runs as a script, outside the ``khai`` package, and in an OpenShell sandbox with
the Python of that sandbox's image.
"""

import ctypes
import json
import os
import platform
import resource
import signal
import stat
import struct
import sys
from collections.abc import Iterator

FAILED = 125
# Landlock (linux/landlock.h); its calls have the same numbers on every architecture.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
LIST = 8  # read a folder: the names in it and in those below it
READ = 1 | 4 | LIST  # execute, read a file, read a folder
ON_FILE = 1 | 2 | 4 | 1 << 14 | 1 << 15  # the rights a rule on a file, not a folder, may hold
PR_SET_NO_NEW_PRIVS, PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 38, 22, 2
PR_SET_CHILD_SUBREAPER = 36
# seccomp: each architecture's audit value and its numbers for socket and io_uring_setup
ARCHITECTURES = {"x86_64": (0xC000003E, 41, 425), "aarch64": (0xC00000B7, 198, 425)}
ALLOW, DENY = 0x7FFF0000, 0x00050000 | 13  # SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO with EACCES
AF_UNIX = 1
X32 = 0x40000000  # x32 calls are numbered from here


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def supported() -> bool:
    """Whether this machine can narrow a command: Landlock, on an architecture the filter knows."""
    return platform.machine() in ARCHITECTURES and landlock_abi() >= 1


def landlock_abi() -> int:
    """The Landlock ABI version the kernel offers; 0 without Landlock."""
    try:
        return _call(CREATE_RULESET, None, 0, CREATE_RULESET_VERSION)
    except OSError:
        return 0


def narrow(read: list[str], closed: list[str], write: list[str], memory_bytes: "int | None") -> None:
    """Narrow this process, and every process it starts from now on, as the module says."""
    if memory_bytes is not None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = memory_bytes if hard == resource.RLIM_INFINITY else min(memory_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if _prctl(PR_SET_NO_NEW_PRIVS, 1):
        raise OSError(ctypes.get_errno(), "no_new_privs could not be set")
    _landlock(read, closed, write)
    _filter_calls()


def _landlock(read: list[str], closed: list[str], write: list[str]) -> None:
    abi = landlock_abi()
    if abi < 1:
        raise OSError("the kernel has no Landlock")
    handled = (1 << 13) - 1  # ABI 1; later ABIs add rights
    for version, right in ((2, 1 << 13), (3, 1 << 14), (5, 1 << 15)):  # refer, truncate, ioctl_dev
        if abi >= version:
            handled |= right
    attributes = _RulesetAttr(handled)
    ruleset = _call(CREATE_RULESET, ctypes.byref(attributes), ctypes.sizeof(attributes), 0)
    kept = sorted({os.path.realpath(path) for path in closed})
    try:
        for path in read:
            for opened, rights in _opened(os.path.realpath(path), kept):
                _allow(ruleset, opened, rights)
        for path in write:
            _allow(ruleset, os.path.realpath(path), handled)
        _call(RESTRICT_SELF, ruleset, 0)
    finally:
        os.close(ruleset)


def _opened(path: str, closed: list[str]) -> Iterator[tuple[str, int]]:
    """The rules (path and rights) that open ``path``, but not what is in ``closed``; all of them real paths.
    A rule holds for all that is below its path and no other rule can take from it. So a folder that
    holds something closed only gets the right to list names, and everything in it that may be read a rule
    of its own. A link gets none: what it leads to has its own rule, or is not for the command."""
    below = [one for one in closed if _inside(one, path)]
    if any(_inside(path, one) for one in closed):
        yield path, LIST
    elif not below:
        yield path, READ
    else:
        yield path, LIST
        try:
            with os.scandir(path) as entries:
                children = [entry.path for entry in entries if not entry.is_symlink()]
        except (FileNotFoundError, NotADirectoryError, PermissionError):  # so it opens nothing
            return
        for child in children:
            yield from _opened(child, below)


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def _allow(ruleset: int, path: str, rights: int) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:  # a folder this machine does not have
        return
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            rights &= ON_FILE
        if rights:
            _call(ADD_RULE, ruleset, RULE_PATH_BENEATH, ctypes.byref(_PathBeneath(rights, fd)), 0)
    finally:
        os.close(fd)


def _filter_calls() -> None:
    arch, socket_call, io_uring_setup = ARCHITECTURES[platform.machine()]

    def op(code: int, k: int, jump_true: int = 0, jump_false: int = 0) -> bytes:
        return struct.pack("=HBBI", code, jump_true, jump_false, k)

    load, equal, at_least, give = 0x20, 0x15, 0x35, 0x06  # BPF_LD|W|ABS, JMP|JEQ|K, JMP|JGE|K, RET|K
    program = b"".join((
        op(load, 4),  # 0: the call's architecture
        op(equal, arch, 1, 0),  # 1: this machine's: to 3
        op(give, DENY),  # 2: another ABI's call
        op(load, 0),  # 3: the call's number
        op(at_least, X32, 5, 0),  # 4: an x32 call: to 10
        op(equal, io_uring_setup, 4, 0),  # 5: to 10
        op(equal, socket_call, 0, 2),  # 6: socket: to 7; any other call: to 9
        op(load, 16),  # 7: its family, the low half of its first argument
        op(equal, AF_UNIX, 0, 1),  # 8: AF_UNIX: to 9; any other family: to 10
        op(give, ALLOW),  # 9
        op(give, DENY),  # 10
    ))
    code = ctypes.create_string_buffer(program, len(program))
    filter_program = _Program(len(program) // 8, ctypes.cast(code, ctypes.c_void_p))
    if _prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(filter_program)):
        raise OSError(ctypes.get_errno(), "the seccomp filter could not be set")


def run(command: list[str]) -> int:
    """Run the command until it ends, or until SIGTERM. End what it leaves behind; its exit code."""
    _prctl(PR_SET_CHILD_SUBREAPER, 1)  # who loses its parent among its children becomes one of this process
    main = os.fork()
    if main == 0:
        try:
            os.execvp(command[0], command)
        except OSError as error:
            why = f"The script was not run: {command[0]} could not start ({error})"
            print(why, file=sys.stderr, flush=True)
        os._exit(FAILED)

    def stop(*_: object) -> None:
        try:
            os.kill(main, signal.SIGKILL)
        except ProcessLookupError:  # it has just ended
            pass

    signal.signal(signal.SIGTERM, stop)
    ended = 0
    while ended != main:
        ended, status = os.wait()
    while left := _children():
        for process in left:
            os.kill(process, signal.SIGKILL)  # not reaped yet, so it is still there
            os.waitpid(process, 0)
    return 128 + os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)


def _children() -> list[int]:
    """The processes that this one has started, or that have become its own. None can be found where the rules
    do not open ``/proc``."""
    own, found = str(os.getpid()), []
    try:
        processes = [name for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return []
    for name in processes:
        try:
            with open(f"/proc/{name}/stat") as file:
                parent = file.read().rsplit(")", 1)[1].split()[1]  # after the command: its state, its parent
        except (OSError, IndexError):  # it has just ended
            continue
        if parent == own:
            found.append(int(name))
    return found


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


def main(argv: list[str]) -> None:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: confine.py RULES -- COMMAND [ARGUMENT]...", file=sys.stderr)
        sys.exit(2)
    try:
        rules = json.loads(argv[1])
        narrow(rules["read"], rules["closed"], rules["write"], rules["memory_bytes"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"The script was not run: it could not be narrowed ({error})", file=sys.stderr)
        sys.exit(FAILED)
    sys.exit(run(argv[3:]))


if __name__ == "__main__":
    main(sys.argv)
