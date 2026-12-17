import ast
import subprocess
import sys

import pytest


def run_cli(tmp_path, module, *options):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pybind11_stubgen",
            module,
            "-o",
            str(tmp_path / "stubs"),
            *options,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert "Traceback" not in result.stderr, result.stderr
    return result


@pytest.mark.parametrize(
    "option",
    [
        "--numpy-array-wrap-with-annotated",
        "--numpy-array-remove-parameters",
        "--numpy-array-use-type-var",
    ],
)
def test_numpy_cli_flags(tmp_path, option):
    result = run_cli(tmp_path, "demo._bindings.numpy", option, "--exit-code")
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    files = list((tmp_path / "stubs").rglob("*.pyi"))
    assert files
    source = "\n".join(path.read_text() for path in files)
    ast.parse(source)
    assert "def get_ndarray_float64" in source
    # Pybind11 3 emits NDArray annotations, which these legacy-array flags
    # intentionally leave unchanged.
    assert "numpy.ndarray" in source or "numpy.typing.NDArray" in source
    if "numpy.typing.NDArray" not in source:
        if option == "--numpy-array-remove-parameters":
            assert "numpy.ndarray[" not in source
            assert "typing.Annotated[numpy.ndarray" not in source
        elif option == "--numpy-array-wrap-with-annotated":
            assert "typing.Annotated[numpy.ndarray, numpy.float64]" in source
        else:
            assert "numpy.ndarray[typing.Any, numpy.dtype[numpy.float64]]" in source


@pytest.mark.parametrize("enabled", [False, True])
def test_numpy_arraylike_to_ndarray(tmp_path, enabled):
    location = tmp_path / "arraylike_example.py"
    location.write_text(
        "def consume(*args, **kwargs):\n"
        '    """consume(column: typing.Annotated[numpy.typing.ArrayLike, numpy.int64], '
        "book: collections.abc.Sequence[typing.Annotated[numpy.typing.ArrayLike, "
        "numpy.float64] | None], plain: numpy.typing.ArrayLike, "
        "shaped: typing.Annotated[numpy.typing.ArrayLike, numpy.int64, 1], "
        "label: typing.Annotated[str, int], "
        "metadata: typing.Annotated[numpy.typing.ArrayLike, 1], "
        "result: numpy.typing.NDArray[numpy.float64]) -> None"
        '"""\n'
    )
    options = ["--numpy-arraylike-to-ndarray"] if enabled else []
    result = run_cli(
        tmp_path, location.stem, "--location", str(location), "--exit-code", *options
    )
    assert result.returncode == 0, result.stderr
    assert not result.stderr

    source = (tmp_path / "stubs" / "arraylike_example.pyi").read_text()
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    args = {arg.arg: ast.unparse(arg.annotation) for arg in function.args.args}

    if enabled:
        assert args["column"] == "numpy.typing.NDArray[numpy.int64]"
        assert args["book"] == (
            "collections.abc.Sequence[numpy.typing.NDArray[numpy.float64] | None]"
        )
        assert "import numpy.typing" in source
    else:
        assert args["column"] == "typing.Annotated[numpy.typing.ArrayLike, numpy.int64]"
        assert args["book"] == (
            "collections.abc.Sequence"
            "[typing.Annotated[numpy.typing.ArrayLike, numpy.float64] | None]"
        )
    assert args["plain"] == "numpy.typing.ArrayLike"
    assert args["shaped"] == (
        "typing.Annotated[numpy.typing.ArrayLike, numpy.int64, 1]"
    )
    assert args["label"] == "typing.Annotated[str, int]"
    assert args["metadata"] == "typing.Annotated[numpy.typing.ArrayLike, 1]"
    assert args["result"] == "numpy.typing.NDArray[numpy.float64]"


def test_explicit_module_location(tmp_path):
    location = tmp_path / "external_module.py"
    location.write_text("def answer() -> int:\n    return 42\n")
    result = run_cli(
        tmp_path, "external_module", "--location", str(location), "--exit-code"
    )
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    source = (tmp_path / "stubs" / "external_module.pyi").read_text()
    ast.parse(source)
    assert "def answer() -> int:" in source


def test_location_requires_one_module(tmp_path):
    location = tmp_path / "external_module.py"
    location.write_text("")
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pybind11_stubgen",
            "--location",
            str(location),
            "first",
            "second",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--location requires exactly one module" in result.stderr
    assert not (tmp_path / "stubs").exists()


def test_location_missing_file(tmp_path):
    result = run_cli(tmp_path, "missing", "--location", str(tmp_path / "missing.py"))
    assert result.returncode == 2
    assert "does not exist" in result.stderr


def test_dry_run(tmp_path):
    result = run_cli(tmp_path, "demo._bindings.numpy", "--dry-run", "--exit-code")
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert not (tmp_path / "stubs").exists()


@pytest.mark.parametrize("print_raw", [False, True])
def test_print_invalid_expressions(tmp_path, print_raw):
    options = ["--print-invalid-expressions-as-is"] if print_raw else []
    result = run_cli(tmp_path, "demo._bindings.flawed_bindings", *options)
    # Without --exit-code, diagnostics do not prevent writing partial stubs.
    assert result.returncode == 0, result.stderr
    assert "Invalid expression" in result.stderr
    files = list((tmp_path / "stubs").rglob("*.pyi"))
    assert files
    source = "\n".join(path.read_text() for path in files)
    assert ("(anonymous namespace)::Unbound" in source) == print_raw
    if not print_raw:
        ast.parse(source)
