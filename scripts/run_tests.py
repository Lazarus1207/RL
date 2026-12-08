"""A minimal test runner for environments without pytest.

It collects the ``test_*`` functions of the given modules, runs them, and
reports the outcome.  It supports the small subset of pytest that the test
suite uses: ``pytest.raises`` as a context manager, ``pytest.fixture``,
``pytest.importorskip`` and plain ``assert``.

If a real ``pytest`` installation is importable, it is used as-is -- the
runner then only provides the collection loop, and the real pytest provides
the fixtures.  Otherwise a small stand-in module is installed so that the
test suite still runs on a bare interpreter.

Usage::

    python scripts/run_tests.py tests.test_ir tests.test_verify
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback
from typing import Any, Callable, List, Tuple

if "pytest" not in sys.modules:
    try:
        # A real pytest is available: use it so that fixtures, markers and
        # ``importorskip`` behave exactly as they do under ``pytest`` itself.
        import pytest as _pytest  # noqa: F401
    except ImportError:
        import types

        _pytest = types.ModuleType("pytest")

        class _Skipped(Exception):
            pass

        class _Raises:
            def __init__(self, expected, match=None):
                self.expected = expected
                self.match = match
                self.value = None

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None:
                    raise AssertionError(f"DID NOT RAISE {self.expected!r}")
                if not issubclass(exc_type, self.expected):
                    return False
                self.value = exc
                if self.match is not None:
                    import re

                    if not re.search(self.match, str(exc)):
                        raise AssertionError(
                            f"the message {str(exc)!r} does not match {self.match!r}"
                        )
                return True

        def raises(expected, match=None):
            return _Raises(expected, match)

        def fail(message=""):
            raise AssertionError(message)

        def skip(reason=""):
            raise _Skipped(reason)

        def importorskip(modname, minversion=None, reason=None):
            try:
                return __import__(modname)
            except ImportError:
                raise _Skipped(reason or f"could not import {modname!r}")

        def fixture(func=None, **kwargs):
            """A stand-in for ``pytest.fixture``.

            The stand-in records the wrapped function so that the collector
            can call it and pass its result to the test method.
            """
            scope = kwargs.get("scope", "function")

            def decorator(f):
                f.__nl2mp_fixture_scope__ = scope
                return f

            if func is not None:
                return decorator(func)
            return decorator

        def mark(*args, **kwargs):
            def decorator(func):
                return func

            if args and callable(args[0]):
                return args[0]
            return decorator

        _pytest.raises = raises
        _pytest.fail = fail
        _pytest.skip = skip
        _pytest.importorskip = importorskip
        _pytest.fixture = fixture
        _pytest.mark = mark
        _pytest.skip_exception = _Skipped
        sys.modules["pytest"] = _pytest


def collect(module_name: str) -> List[Tuple[str, Callable[[], Any]]]:
    """Collect the test functions of a module.

    Both plain functions and the methods of ``Test*`` classes are collected.
    A test method receives the instance of its class, so it is wrapped.
    """
    module = importlib.import_module(module_name)
    tests: List[Tuple[str, Callable[[], Any]]] = []

    for name in sorted(dir(module)):
        if not name.startswith("test_"):
            continue
        func = getattr(module, name)
        if callable(func):
            tests.append((f"{module_name}::{name}", _bind_module_fixture(module, func)))

    for name in sorted(dir(module)):
        if not name.startswith("Test"):
            continue
        klass = getattr(module, name)
        if not isinstance(klass, type):
            continue
        for method_name in sorted(dir(klass)):
            if not method_name.startswith("test_"):
                continue
            method = getattr(klass, method_name)
            if not callable(method):
                continue
            tests.append(
                (
                    f"{module_name}::{name}::{method_name}",
                    _bind(module, klass, method),
                )
            )
    return tests


def _bind_module_fixture(module, func):
    """Call a module-level test, supplying module-level fixtures if needed."""
    import inspect

    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return func

    if not signature.parameters:
        return func

    def wrapper():
        kwargs = {}
        for arg_name in signature.parameters:
            kwargs[arg_name] = _resolve_fixture(module, None, arg_name, func)
        return func(**kwargs)

    wrapper.__name__ = func.__name__
    return wrapper


def _resolve_fixture(module, instance, arg_name, func):
    """Produce the value of one fixture argument.

    A fixture may live on the class or on the module.  Module-scoped
    fixtures are cached on the module, so that a module-scoped fixture is
    created once and shared by every test that asks for it.
    """
    candidates = []
    if instance is not None:
        candidates.append(instance)
    candidates.append(module)

    builtin = _builtin_fixture(module, arg_name)
    if builtin is not None:
        return builtin

    for holder in candidates:
        provider = getattr(holder, arg_name, None)
        if provider is None or not callable(provider):
            continue
        plain = _unwrap_fixture(provider)
        cache = getattr(module, "__nl2mp_fixture_cache__", None)
        if cache is None:
            cache = {}
            setattr(module, "__nl2mp_fixture_cache__", cache)
        scope = getattr(plain, "__nl2mp_fixture_scope__", "function")
        key = (arg_name, scope)
        if scope == "module" and key in cache:
            return cache[key]
        value = _call_fixture(plain, module, instance, arg_name)
        if scope == "module":
            cache[key] = value
        return value

    raise AssertionError(
        f"no fixture named {arg_name!r} for {getattr(func, '__name__', func)}"
    )


def _call_fixture(plain, module, instance, arg_name):
    """Call a fixture, resolving the fixtures that it itself asks for."""
    import inspect

    try:
        signature = inspect.signature(plain)
    except (TypeError, ValueError):
        return plain()

    kwargs = {}
    for parameter in signature.parameters:
        if parameter == "self":
            continue
        kwargs[parameter] = _resolve_fixture(
            module, instance, parameter, plain
        )
    return plain(**kwargs)


def _builtin_fixture(module, arg_name):
    """Provide the handful of pytest built-in fixtures the suite uses.

    Only ``tmp_path`` and ``tmp_path_factory`` are needed today.  They are
    backed by a temporary directory that lives as long as the module does.
    """
    if arg_name not in ("tmp_path", "tmp_path_factory"):
        return None

    import pathlib
    import tempfile

    root = getattr(module, "__nl2mp_tmp_root__", None)
    if root is None:
        root = tempfile.mkdtemp(prefix="nl2mp-tests-")
        setattr(module, "__nl2mp_tmp_root__", root)
    root_path = pathlib.Path(root)

    if arg_name == "tmp_path":
        path = root_path / f"t{len(list(root_path.iterdir()))}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    class _Factory:
        def __init__(self, base):
            self._base = base
            self._counter = 0

        def mktemp(self, name, numbered=True):
            self._counter += 1
            path = self._base / f"{name}{self._counter}"
            path.mkdir(parents=True, exist_ok=True)
            return path

    return _Factory(root_path)


def _unwrap_fixture(provider):
    """Return the plain function behind a pytest fixture.

    Two layouts have to be supported:

    * pytest 9 wraps the fixture in a ``FixtureFunctionDefinition``; the
      plain function is reachable through ``_get_wrapped_function()`` or
      through ``__wrapped__``.
    * older pytest versions wrap it in a guard object that keeps the
      original function on ``__pytest_wrapped__``.

    The scope is recorded so that a module-scoped fixture is created only
    once and shared by every test that asks for it.
    """
    plain = provider
    getter = getattr(plain, "_get_wrapped_function", None)
    if callable(getter):
        try:
            plain = getter()
        except TypeError:
            plain = getter
    else:
        wrapped = getattr(plain, "__pytest_wrapped__", None)
        if wrapped is not None:
            plain = getattr(wrapped, "obj", plain)
        else:
            inner = getattr(plain, "__wrapped__", None)
            if inner is not None:
                plain = inner

    scope = getattr(plain, "_pytestfixturefunction", None)
    if scope is not None:
        scope_name = getattr(scope, "scope", "function")
    else:
        scope_name = getattr(plain, "__nl2mp_fixture_scope__", "function")
    try:
        plain.__nl2mp_fixture_scope__ = scope_name
    except (AttributeError, TypeError):
        # A bound method cannot carry attributes; the caller falls back to
        # the default scope, which is correct for function-scoped fixtures.
        pass
    return plain


def _bind(module, klass, method):
    """Bind a test method to a fresh instance of its class.

    If the method asks for arguments (pytest fixtures), the values are
    produced by calling the fixture of the same name, which may be defined
    on the class or on the module.
    """
    import inspect

    def wrapper():
        instance = klass()
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return method(instance)

        kwargs = {}
        for arg_name in signature.parameters:
            if arg_name == "self":
                continue
            kwargs[arg_name] = _resolve_fixture(module, instance, arg_name, method)
        return method(instance, **kwargs)

    wrapper.__name__ = method.__name__
    return wrapper


def main(argv: List[str]) -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)

    module_names = argv[1:]
    if not module_names:
        tests_dir = os.path.join(root, "tests")
        module_names = [
            f"tests.{name[:-3]}"
            for name in sorted(os.listdir(tests_dir))
            if name.startswith("test_") and name.endswith(".py")
        ]

    passed = 0
    failed: List[Tuple[str, str]] = []
    skipped = 0

    for module_name in module_names:
        try:
            tests = collect(module_name)
        except Exception:
            failed.append((module_name, traceback.format_exc()))
            print(f"FAIL  {module_name}: could not be imported")
            continue
        for label, func in tests:
            try:
                func()
                passed += 1
                print(f"PASS  {label}")
            except Exception as exc:
                if type(exc).__name__ == "_Skipped":
                    skipped += 1
                    print(f"SKIP  {label}: {exc}")
                    continue
                failed.append((label, traceback.format_exc()))
                print(f"FAIL  {label}: {type(exc).__name__}: {exc}")

    print()
    print(f"{passed} passed, {len(failed)} failed, {skipped} skipped")
    if failed:
        print()
        for label, tb in failed:
            print("=" * 70)
            print(label)
            print(tb)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))