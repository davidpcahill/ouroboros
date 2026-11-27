"""Grader protocol helper. The harness writes this file next to every evaluator as
``ouro_eval.py``; evaluators call :func:`run`.

Protocol (designed so the graded program cannot forge or steer its own score):

1. The harness sends one JSON line on stdin: ``{"nonce": ..., "seeds": [...], "keep": [...]}``.
2. ``prepare(seed)`` builds every seed's data in this process. Then everything in the
   grading directory except the paths listed in ``keep`` (the solution, this file and
   the task's ``solution_files``) is deleted: the evaluator, the support files, and
   whatever ``prepare`` unpacked or cached there (HOME and TMPDIR point inside it), so
   the solution can read neither the scoring code nor the data behind the scores.
   Without ``keep`` (a manual run) nothing is deleted. With ``"keep_evaluator": true``
   nothing is deleted and the grading directory stays on ``sys.path``, for evaluators
   that start ``spawn`` worker processes (which re-run ``evaluate.py`` from disk).
3. The solution never runs in this process. A child interpreter imports it and serves
   it over a private JSON-lines RPC on two pipes. The child's stdout is this process's
   stderr, so its prints cannot reach the result channel, and it never sees the nonce,
   the seeds or the prepared data, only the arguments ``evaluate`` passes it. On Linux
   this process is made non-dumpable first, so a same-uid child cannot read its memory
   or file descriptors through /proc or ptrace. Once the child runs it can write to the
   grading directory, so that directory and everything under it are dropped from
   ``sys.path`` here, and the stdlib modules that formatting a traceback imports are
   imported up front: import helper modules and read support files at import time or
   in ``prepare``. A ``spawn``/``forkserver`` worker started after the deletion fails
   at once with an error saying so, instead of dying in a loop until the time limit.
4. ``evaluate(solution, data)`` returns ``(score, metrics)``. ``solution`` is a proxy
   for the solution module: attribute reads and calls run in the child. JSON-like
   results (None, bools, numbers, strings, lists, tuples, dicts, numpy-like arrays and
   scalars) come back as values, tuples as lists. Anything else (an instance, a
   returned closure, an iterator) comes back as a handle whose attributes, calls,
   iteration, ``len``, indexing, truthiness and number conversions are proxied in turn.
   Arguments are passed by value the same way: a callable becomes a stub the solution
   can call back, and other unsupported values are refused with TypeError. A solution
   exception is re-raised here with the same builtin type when there is one (so
   ``except ValueError`` still works), otherwise as :class:`RemoteError`, and carries
   ``remote_type``, ``remote_message`` and ``remote_traceback``. Module-level
   ``random.seed()`` calls made during evaluation are mirrored into the child.
5. The child is stopped, then the result line, carrying the nonce, is written straight
   to fd 1 and the process exits with ``os._exit``. Per-seed metrics are listed in seed
   order without the seeds themselves: the harness knows the order.
"""

import builtins
import errno
import importlib.util
import json
import math
import operator
import os
import random
import signal
import subprocess
import sys
import threading
import traceback
import types

# Formatting a traceback imports these lazily the first time (source lines, caret
# anchors, "did you mean" suggestions). Import them now, before the solution can write
# files, so no stdlib import is left to resolve once it runs.
import ast  # noqa: F401
import linecache  # noqa: F401
import token  # noqa: F401
import tokenize  # noqa: F401
import unicodedata  # noqa: F401

try:
    import _suggestions  # noqa: F401  (Python 3.13+)
except ImportError:
    pass

_dumps = json.dumps
_isfinite = math.isfinite
_write = os.write
_exit = os._exit
_format_exc = traceback.format_exc
_encode = json.JSONEncoder(separators=(",", ":"), check_circular=False).encode

_PLAIN = frozenset({str, int, float, bool, type(None)})
_METHOD_TYPES = (types.FunctionType, types.BuiltinFunctionType, types.MethodDescriptorType,
                 types.ClassMethodDescriptorType, classmethod, staticmethod)
_OPS = {
    "iter": iter, "next": next, "len": len, "bool": bool, "int": int, "float": float, "index": operator.index,
    "repr": repr, "str": str, "dir": dir, "getitem": operator.getitem, "setitem": operator.setitem,
    "delitem": operator.delitem, "contains": operator.contains,
}
_ERRORS = {n: c for n, c in vars(builtins).items() if isinstance(c, type) and issubclass(c, Exception)}
_ARITY = {"r": 2, "e": 4, "f": 2, "c": 4}  # what the child may send the parent
_NO = object()
_UNKNOWN_TYPE = (frozenset(), "object")


class RemoteError(Exception):
    """An exception from the other process, or a failure of the process itself."""


def _error(name, message, tb):
    cls = _ERRORS.get(name)
    try:
        e = cls(message) if cls is not None else RemoteError(f"{name}: {message}")
    except Exception:  # builtins with mandatory extra arguments, e.g. UnicodeDecodeError
        e = RemoteError(f"{name}: {message}")
    e.remote_type, e.remote_message, e.remote_traceback = name, message, tb
    return e


def _text(e):
    try:
        return str(e)[:4000]
    except BaseException:
        return "<unprintable>"


def _key(k):
    if type(k) is list:
        return tuple(_key(x) for x in k)
    if type(k) is dict:
        raise TypeError("unhashable dict key")
    return k


def _convertible(v):
    """The value json.dumps would accept for `v`, or numpy-like data as lists."""
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, str):
        return str(v)
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, dict):
        return dict(v)
    t = type(v)  # looked up on the type, so a class or module defining tolist is not data
    if hasattr(t, "tolist") and hasattr(t, "dtype"):
        return v.tolist()
    return _NO


def _methods(t):
    kinds = {}
    for k in reversed(getattr(t, "__mro__", (t,))):
        for name, attr in vars(k).items():
            kinds[name] = isinstance(attr, _METHOD_TYPES)
    return sorted(n for n, is_method in kinds.items() if is_method and not n.startswith("__"))


def _solution_traceback(e):
    try:
        tb = e.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename == __file__:
            tb = tb.tb_next
        return "".join(traceback.format_exception(type(e), e, tb))[-3000:]
    except BaseException:
        return ""


class _Channel:
    """One end of the RPC. Each end exports objects by id (the child whatever the
    solution returns, the parent only callables) and holds handles to the other's."""

    def __init__(self, rfd, wfd):
        self.rfd, self.wfd = rfd, wfd
        self.buf = bytearray()
        self.objs = {}
        self.last_id = 0
        self.free = []  # ids of the peer's objects no handle here refers to any more
        self.decode = json.JSONDecoder(object_hook=self.hook).decode
        self.lock = threading.RLock()

    def send(self, msg):
        line = _encode(msg) + "\n"
        if self.free:
            free, self.free = self.free, []
            line = _encode(["f", free]) + "\n" + line
        data = memoryview(line.encode())
        while data:
            data = data[os.write(self.wfd, data):]

    def recv(self):
        buf = self.buf
        i = buf.find(b"\n")
        while i < 0:
            n = len(buf)
            chunk = os.read(self.rfd, 1 << 16)
            if not chunk:
                raise EOFError
            buf += chunk
            i = buf.find(b"\n", n)
        line = buf[:i]
        del buf[: i + 1]  # consumed even if it does not decode, so the stream stays in step
        return self.decode(line.decode())

    def request(self, msg):
        with self.lock:
            self.send(msg)
            while True:
                m = self.recv()
                kind = m[0]
                if kind == "r":
                    return m[1]
                if kind == "e":
                    raise _error(m[1], m[2], m[3])
                if kind == "f":
                    for i in m[1]:
                        self.objs.pop(i, None)
                else:
                    self.serve(m)

    def enc(self, v):
        t = type(v)
        if t in _PLAIN:
            return v
        if t is list or t is tuple:
            for x in v:
                if type(x) not in _PLAIN:
                    return [self.enc(x) for x in v]
            return v
        if t is dict:
            return self.enc_dict(v)
        return self.enc_other(v)

    def enc_dict(self, v):
        pairs = []
        for k, x in v.items():
            if isinstance(k, dict):
                raise TypeError(f"unhashable dict key of type {type(k).__name__}")
            pairs.append([self.enc(k), self.enc(x)])
        return {"d": pairs}

    def enc_call(self, args, kwargs):
        return self.enc(args), (self.enc_dict(kwargs) if kwargs else None)


class _Parent(_Channel):
    def __init__(self, rfd, wfd, proc, search_path):
        super().__init__(rfd, wfd)
        self.proc = proc
        self.search_path = search_path  # the solution imports as it did in this process
        self.types = {}  # type id -> (method names, type name)
        self.dead = None

    @classmethod
    def start(cls, prune=True, guard_spawn=False):
        here = {os.path.realpath(os.getcwd()), os.path.realpath(os.path.dirname(os.path.abspath(sys.argv[0])))}
        search_path = list(sys.path)
        if prune:
            # The child can write files here and in every subdirectory, and a module
            # planted on our path would run as us.
            sys.path[:] = [p for p in sys.path if not _inside(p, here)]
        if guard_spawn:
            _guard_spawn()  # imports from the stdlib only, now that the path is pruned
        _harden()
        r, child_w = os.pipe()
        child_r, w = os.pipe()
        flags = getattr(subprocess, "_args_from_interpreter_flags", list)()
        proc = subprocess.Popen(
            [sys.executable, *flags, os.path.abspath(__file__), "--serve", str(child_r), str(child_w)],
            stdin=subprocess.DEVNULL, stdout=2, pass_fds=(child_r, child_w),
        )
        os.close(child_r)
        os.close(child_w)
        return cls(r, w, proc, search_path)

    def load(self, path):
        return self.request(["load", self.search_path, list(sys.argv), path])

    def hook(self, d):
        if "h" in d:
            if "m" in d:
                self.types[d["t"]] = (frozenset(d["m"]), str(d["n"]))
            return _Remote(self, d["h"], self.types.get(d.get("t"), _UNKNOWN_TYPE))
        if "d" in d:
            return {_key(k): v for k, v in d["d"]}
        return self.objs[d["r"]]

    def broken(self, reason, wait=False):
        code = self.proc.poll()
        if code is None and wait:
            try:
                code = self.proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        self.dead = reason + (f" (exit code {code})" if code is not None else "")
        return RemoteError(self.dead)

    def request(self, msg):
        if self.dead:
            raise RemoteError(self.dead)
        return super().request(msg)

    def send(self, msg):
        try:
            super().send(msg)
        except OSError as e:
            raise self.broken(f"cannot reach the solution process ({e})", wait=True) from None

    def recv(self):
        try:
            m = super().recv()
            if type(m) is not list or len(m) != _ARITY[m[0]]:
                raise ValueError("unexpected message")
            if m[0] == "e" and not all(type(x) is str for x in m[1:]):
                raise ValueError("unexpected error message")
            if m[0] == "f" and not (type(m[1]) is list and all(type(i) is int for i in m[1])):
                raise ValueError("unexpected release message")
            return m
        except EOFError:
            raise self.broken("the solution process exited", wait=True) from None
        except Exception as e:
            raise self.broken(f"malformed message from the solution process ({type(e).__name__}: {_text(e)})") from None

    def serve(self, m):
        # The child may only call back what the evaluator passed it: never attribute
        # access, which would walk from a callable to this process's globals.
        try:
            res = self.objs[m[1]](*m[2], **(m[3] or {}))
            reply = ["r", self.enc(res)]
        except Exception as e:
            reply = ["e", type(e).__name__, _text(e), ""]
        self.send(reply)

    def enc_other(self, v):
        if type(v) is _Remote:
            return {"r": v._ouro_ref}
        if type(v) is _Method:
            return self.enc(v._ouro_resolve())
        c = _convertible(v)
        if c is not _NO:
            return self.enc(c)
        if callable(v):
            self.last_id += 1
            self.objs[self.last_id] = v
            return {"h": self.last_id}
        raise TypeError(
            f"cannot pass a {type(v).__name__} to the solution process: pass numbers, strings, None, "
            "lists, tuples, dicts, callables or objects the solution returned"
        )

    def close(self):
        self.dead = "the solution process was stopped"
        for fd in (self.wfd, self.rfd):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class _Child(_Channel):
    def __init__(self, rfd, wfd):
        super().__init__(rfd, wfd)
        self.types = {}  # type -> id, so a type's method names are sent once
        self.main = threading.get_ident()

    def hook(self, d):
        if "h" in d:
            return _Stub(self, d["h"])
        if "d" in d:
            return {_key(k): v for k, v in d["d"]}
        return self.objs[d["r"]]

    def enc_other(self, v):
        if type(v) is _Stub:
            return {"r": v._ouro_ref}
        c = _convertible(v)
        if c is not _NO:
            return self.enc(c)
        self.last_id += 1
        self.objs[self.last_id] = v
        out = {"h": self.last_id}
        t = type(v)
        tid = self.types.get(t)
        if tid is None:
            tid = self.types[t] = len(self.types) + 1
            out["n"] = str(getattr(t, "__qualname__", "object"))
            out["m"] = _methods(t)
        out["t"] = tid
        return out

    def serve(self, m):
        try:
            op = m[0]
            if op == "m":
                res = getattr(self.objs[m[1]], m[2])(*m[3], **(m[4] or {}))
            elif op == "c":
                res = self.objs[m[1]](*m[2], **(m[3] or {}))
            elif op == "g":
                res = getattr(self.objs[m[1]], m[2])
            elif op == "o":
                res = _OPS[m[2]](self.objs[m[1]], *m[3])
            elif op == "s":
                res = setattr(self.objs[m[1]], m[2], m[3])
            elif op == "x":
                res = delattr(self.objs[m[1]], m[2])
            elif op == "seed":
                version, internal, gauss = m[1]
                res = random.setstate((version, tuple(internal), gauss))
            elif op == "load":
                sys.path[:], sys.argv[:] = m[1], m[2]
                res = load_solution(m[3])
            else:
                raise ValueError(f"unknown request {op!r}")
            reply = ["r", self.enc(res)]
        except BaseException as e:  # SystemExit/KeyboardInterrupt from solution code included
            reply = ["e", type(e).__name__, _text(e), _solution_traceback(e)]
        self.send(reply)

    def loop(self):
        while True:
            try:
                m = self.recv()
            except EOFError:
                return
            except Exception as e:  # answer an undecodable request so the parent does not wait forever
                self.send(["e", type(e).__name__, _text(e), ""])
                continue
            if m[0] == "f":
                for i in m[1]:
                    self.objs.pop(i, None)
            else:
                self.serve(m)


class _Remote:
    """A handle to an object in the solution process."""

    __slots__ = ("_ouro_ch", "_ouro_ref", "_ouro_type")

    def __init__(self, ch, ref, typ):
        object.__setattr__(self, "_ouro_ch", ch)
        object.__setattr__(self, "_ouro_ref", ref)
        object.__setattr__(self, "_ouro_type", typ)

    def __del__(self):
        try:
            self._ouro_ch.free.append(self._ouro_ref)
        except Exception:
            pass

    def _ouro_op(self, op, *args):
        ch = self._ouro_ch
        return ch.request(["o", self._ouro_ref, op, ch.enc(args)])

    def __getattr__(self, name):
        if name.startswith("_ouro_"):
            raise AttributeError(name)
        if name in self._ouro_type[0]:
            return _Method(self, name)  # called as a method in one round trip
        return self._ouro_ch.request(["g", self._ouro_ref, name])

    def __setattr__(self, name, value):
        self._ouro_ch.request(["s", self._ouro_ref, name, self._ouro_ch.enc(value)])

    def __delattr__(self, name):
        self._ouro_ch.request(["x", self._ouro_ref, name])

    def __call__(self, *args, **kwargs):
        ch = self._ouro_ch
        return ch.request(["c", self._ouro_ref, *ch.enc_call(args, kwargs)])

    def __iter__(self):
        return self._ouro_op("iter")

    def __next__(self):
        return self._ouro_op("next")

    def __len__(self):
        return self._ouro_op("len")

    def __bool__(self):
        return self._ouro_op("bool")

    def __int__(self):
        return self._ouro_op("int")

    def __float__(self):
        return self._ouro_op("float")

    def __index__(self):
        return self._ouro_op("index")

    def __getitem__(self, key):
        return self._ouro_op("getitem", key)

    def __setitem__(self, key, value):
        self._ouro_op("setitem", key, value)

    def __delitem__(self, key):
        self._ouro_op("delitem", key)

    def __contains__(self, item):
        return self._ouro_op("contains", item)

    def __dir__(self):
        return self._ouro_op("dir")

    def __repr__(self):
        try:
            r = self._ouro_op("repr")
        except Exception:
            r = None
        return r if type(r) is str else f"<solution {self._ouro_type[1]} object>"

    def __str__(self):
        try:
            r = self._ouro_op("str")
        except Exception:
            r = None
        return r if type(r) is str else repr(self)

    def __reduce_ex__(self, protocol):
        raise TypeError("a handle to a solution object cannot be copied or pickled")


class _Method:
    """``handle.name`` for a method of the solution object's type, not yet resolved."""

    __slots__ = ("_ouro_obj", "_ouro_name")

    def __init__(self, obj, name):
        object.__setattr__(self, "_ouro_obj", obj)
        object.__setattr__(self, "_ouro_name", name)

    def __call__(self, *args, **kwargs):
        obj = self._ouro_obj
        ch = obj._ouro_ch
        return ch.request(["m", obj._ouro_ref, self._ouro_name, *ch.enc_call(args, kwargs)])

    def _ouro_resolve(self):
        obj = self._ouro_obj
        return obj._ouro_ch.request(["g", obj._ouro_ref, self._ouro_name])

    def __getattr__(self, name):
        if name.startswith("_ouro_"):
            raise AttributeError(name)
        return getattr(self._ouro_resolve(), name)

    def __repr__(self):
        return f"<solution method {self._ouro_name}>"


class _Stub:
    """In the solution process: a callable the evaluator passed; calling it runs it there."""

    __slots__ = ("_ouro_ch", "_ouro_ref")

    def __init__(self, ch, ref):
        self._ouro_ch, self._ouro_ref = ch, ref

    def __del__(self):
        try:
            self._ouro_ch.free.append(self._ouro_ref)
        except Exception:
            pass

    def __call__(self, *args, **kwargs):
        ch = self._ouro_ch
        if threading.get_ident() != ch.main:
            raise RuntimeError("evaluator callbacks can only be called from the main thread")
        return ch.request(["c", self._ouro_ref, *ch.enc_call(args, kwargs)])

    def __repr__(self):
        return "<evaluator callable>"


def _inside(path, roots):
    """Is `path` (a sys.path entry; "" means the current directory) one of `roots` or under one?"""
    try:
        p = os.path.realpath(path or ".")
    except (TypeError, ValueError):
        return False
    for r in roots:
        try:
            if os.path.commonpath([p, r]) == r:
                return True
        except ValueError:  # different drives, or relative against absolute
            pass
    return False


def _sweep(keep):
    """Delete everything in the grading directory (the cwd) except the paths in `keep`
    (relative paths of files or directories), then make TMPDIR and HOME again if they
    live in it. Runs after ``prepare`` and before any solution code, so nothing here can
    have been planted, and links are removed, never followed.

    Returns (every relative path that was there, what could not be deleted).
    """
    root = os.path.realpath(os.getcwd())
    kept = set()
    for k in keep:
        if type(k) is str and k and not os.path.isabs(k):
            k = os.path.normpath(k)
            if k != "." and not k.startswith(".." + os.sep) and k != "..":
                kept.add(k)
    seen, errors, entries = set(), [], []

    def rel(p):
        return os.path.relpath(p, root) if os.path.isabs(p) else os.path.normpath(p)

    def failed(e, p):
        if not isinstance(e, FileNotFoundError) and len(errors) < 20:
            errors.append(f"{rel(p)} ({type(e).__name__}: {e.strerror or e})")

    # Top down, so a directory prepare() made unwritable or unlistable is opened up
    # before it is read; deleted bottom up below.
    for top, dirs, files in os.walk(root, onerror=lambda e: failed(e, e.filename or "?")):
        for name in dirs:
            p = os.path.join(top, name)
            if os.path.islink(p):  # listed with the directories, never descended into
                entries.append((p, False))
                continue
            entries.append((p, True))
            try:
                mode = os.lstat(p).st_mode
                if mode & 0o700 != 0o700:
                    os.chmod(p, mode | 0o700)
            except OSError:
                pass
        entries.extend((os.path.join(top, name), False) for name in files)
    for p, is_dir in reversed(entries):  # what a directory holds comes before it
        r = rel(p)
        seen.add(r)
        if any(r == k or r.startswith(k + os.sep) for k in kept):
            continue
        if is_dir and any(k.startswith(r + os.sep) for k in kept):
            continue
        try:
            if is_dir:
                os.rmdir(p)
            else:
                os.unlink(p)
        except OSError as e:
            if not (is_dir and e.errno in (errno.ENOTEMPTY, errno.EEXIST)):  # its contents are reported
                failed(e, p)
    for var in ("TMPDIR", "HOME"):
        d = os.environ.get(var)
        if d and os.path.realpath(d) != root and _inside(d, (root,)):
            try:
                os.makedirs(d, exist_ok=True)
            except OSError:
                pass
    return seen, errors


_SPAWN_REFUSED = (
    "evaluate() started a worker process with the 'spawn' or 'forkserver' start method (the macOS "
    "default; torch DataLoader workers too). Such a worker re-runs evaluate.py from disk, but "
    "evaluate.py is deleted after prepare() so the solution cannot read it. Use "
    "multiprocessing.get_context('fork') or threads, or set keep_evaluator = true in task.toml"
)
_spawn_refused = threading.Event()
_interrupt_once = threading.Lock()


def _guard_spawn():
    """Make a spawn/forkserver worker fail at once with a clear error. It would die on the
    missing evaluate.py, and a Pool would start replacements until the time limit."""
    try:
        import multiprocessing.spawn as spawn
    except ImportError:
        return
    main = threading.main_thread()
    try:
        if signal.getsignal(signal.SIGINT) in (signal.SIG_IGN, None):  # inherited as ignored
            signal.signal(signal.SIGINT, signal.default_int_handler)
    except (AttributeError, ValueError, OSError):
        pass

    def refuse(name):
        if threading.current_thread() is not main and _interrupt_once.acquire(blocking=False):
            # A Pool replacing workers in its own thread: the main thread waits on the
            # results forever, so interrupt it rather than hang until the time limit.
            _spawn_refused.set()
            try:
                signal.pthread_kill(main.ident, signal.SIGINT)
            except (AttributeError, OSError, ValueError):
                pass
        raise RuntimeError(_SPAWN_REFUSED)

    spawn.get_preparation_data = refuse


_DELETED_HINT = (
    " (evaluate.py and the task's support files are deleted after prepare() and before the solution "
    "starts: read data and import helpers at import time or in prepare(); list files the solution "
    "itself needs in solution_files in task.toml, or set keep_evaluator = true there)"
)


def _deleted_hint(e, seen):
    """The hint above, when `e` (or what it was raised from) is this process failing to
    find a file or module that was in the grading directory before the sweep."""
    if not seen:
        return ""
    names = set()
    for r in seen:
        for part in r.split(os.sep):
            names.add(part)
            names.add(part.split(".")[0])
    root = os.path.realpath(os.getcwd())
    for _ in range(10):
        if e is None:
            break
        if not getattr(e, "remote_type", None):  # not the solution's own error
            if isinstance(e, FileNotFoundError) and type(e.filename) is str:
                p = os.path.realpath(e.filename)
                if _inside(p, (root,)) and os.path.relpath(p, root) in seen:
                    return _DELETED_HINT
            elif isinstance(e, ImportError) and type(e.name) is str and e.name.split(".")[0] in names:
                return _DELETED_HINT
        e = e.__cause__ or e.__context__
    return ""


def _harden():
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
        except Exception:
            pass


def _mirror_random_seed(ch):
    # Evaluators seed the module-level generator for stochastic solutions (bandit does),
    # and that generator now lives in the child.
    seed = random.seed

    def mirrored(*args, **kwargs):
        seed(*args, **kwargs)
        version, internal, gauss = random.getstate()
        ch.request(["seed", [version, internal, gauss]])

    random.seed = mirrored


def _traceback(e):
    tb = _format_exc()
    for _ in range(20):  # the solution-side traceback of the first exception in the chain that has one
        if e is None:
            break
        remote = getattr(e, "remote_traceback", "")
        if remote:
            tb += "\nIn the solution process:\n" + remote
            break
        e = e.__cause__ or e.__context__
    return tb[-3000:]


def _read_request():
    line = sys.stdin.readline()
    req = json.loads(line) if line.strip() else {}
    keep = req.get("keep")
    return (str(req.get("nonce", "")), [int(s) for s in req.get("seeds", [0])],
            keep if type(keep) is list else None, req.get("keep_evaluator") is True)


def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    # Registered like a normal import: dataclasses and pickling look the module up by name.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _serve(rfd, wfd):
    os.set_inheritable(rfd, False)
    os.set_inheritable(wfd, False)
    os.dup2(2, 1)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    _Child(rfd, wfd).loop()
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:
            pass
    os._exit(0)


def run(prepare, evaluate):
    nonce, seeds, keep, keep_evaluator = _read_request()
    path = sys.argv[1] if len(sys.argv) > 1 else "solution.py"
    out = {"nonce": nonce}
    ch = None
    seen = set()
    sweep = keep is not None and not keep_evaluator
    try:
        data = [prepare(s) for s in seeds]
        if sweep:
            seen, errors = _sweep(keep)
            if errors:
                # Reported, not fatal: the grader records it with the grade.
                out["isolation_errors"] = errors
                sys.stderr.write("ouro_eval: could not delete before the solution started: " + "; ".join(errors) + "\n")
        ch = _Parent.start(prune=not keep_evaluator, guard_spawn=sweep)
        mod = ch.load(path)
        _mirror_random_seed(ch)
        scores, per_seed = [], []
        for i, d in enumerate(data):
            score, metrics = evaluate(mod, d)
            if type(score) in (_Remote, _Method):
                raise TypeError("evaluate() must compute the score itself, not return a solution object")
            score = float(score)
            if not _isfinite(score):
                raise ValueError(f"non-finite score on seed number {i + 1} of {len(data)}")
            scores.append(score)
            # No seed here: stdout capture files are on the host, and held-out seeds stay secret.
            per_seed.append({"score": score, **(metrics or {})})
        out["score"] = sum(scores) / len(scores)
        out["metrics"] = {"per_seed": per_seed}
    except BaseException as e:
        out.pop("score", None)
        if isinstance(e, KeyboardInterrupt) and _spawn_refused.is_set():
            out["error"] = f"RuntimeError: {_SPAWN_REFUSED}"
        else:
            out["error"] = f"{getattr(e, 'remote_type', type(e).__name__)}: {getattr(e, 'remote_message', e)}"
            out["error"] += _deleted_hint(e, seen)
        out["traceback"] = _traceback(e)
    if sweep:
        try:  # a refused spawn from a pool's thread from now on must not cut the result short
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
    if ch is not None:
        try:
            ch.close()
        except BaseException:
            pass
    try:
        payload = _dumps(out, default=str)
    except Exception as e:  # metrics that cannot serialise
        payload = _dumps({"nonce": nonce, "score": out.get("score"), "error": out.get("error"), "metrics_error": str(e),
                          "isolation_errors": out.get("isolation_errors")})
    _write(1, ("\n" + payload + "\n").encode())
    _exit(0)


if __name__ == "__main__" and sys.argv[1:2] == ["--serve"]:
    _serve(int(sys.argv[2]), int(sys.argv[3]))
