import textwrap
import subprocess
import sys
from pathlib import Path

import pytest


def test_issue_22(tmp_path, monkeypatch):
    t = textwrap.dedent("""\
        def extracted_function(A):
            return all(A[i] <= A[i + 1] for i in range(len(A) - 1)) or all(A[i] >=
                A[i + 1] for i in range(len(A) - 1))

        def optimized(A):
            return all(A[i] <= A[i + 1] for i in range(len(A) - 1)) and all(A[i] >=
                A[i + 1] for i in range(len(A) - 1))

        def main():
            assert extracted_function([6, 5, 4, 4]) == True
            assert extracted_function([1, 2, 2, 3]) == True
            assert extracted_function([1, 3, 2]) == False

        if __name__ == '__main__':
            main()
        """)

    monkeypatch.chdir(tmp_path)
    Path("t.py").write_text(t)

    subprocess.run([sys.executable, '-m', 'righttyper', 'run', 't.py'])

    assert "def extracted_function(A: list[int]) -> bool" in Path("t.py").read_text()


def test_issue_192(tmp_path, monkeypatch):
    """pkg_resources must be able to resolve files in an instrumented package."""
    pytest.importorskip("pkg_resources")

    monkeypatch.chdir(tmp_path)
    package = tmp_path / "mypkg"
    (package / "templates").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "templates" / "x.pt").write_text("data")
    Path("t.py").write_text(textwrap.dedent("""\
        from pathlib import Path
        import pkg_resources
        import mypkg

        assert type(mypkg.__loader__).__name__ == "RightTyperLoader"
        assert pkg_resources.resource_exists("mypkg", "templates/x.pt")
        assert not pkg_resources.resource_exists("mypkg", "templates/missing.pt")
        assert Path(pkg_resources.resource_filename(
            "mypkg", "templates/x.pt"
        )) == Path("mypkg/templates/x.pt").resolve()
        """))

    subprocess.run([sys.executable, "-m", "righttyper", "run", "t.py"], check=True)


def test_issue_192_pkg_resources_keeps_resource_access(tmp_path, monkeypatch):
    """Wrapping the pkg_resources loader must not hide the original loader's resource API."""
    pytest.importorskip("pkg_resources")

    monkeypatch.chdir(tmp_path)
    Path("t.py").write_text(textwrap.dedent("""\
        import pkgutil
        import importlib.resources
        import pkg_resources

        assert type(pkg_resources.__loader__).__name__ == "_PkgResourcesLoader"
        assert pkgutil.get_data("pkg_resources", "__init__.py") is not None
        assert importlib.resources.files("pkg_resources").joinpath("__init__.py").is_file()
        """))

    subprocess.run([sys.executable, "-m", "righttyper", "run", "t.py"], check=True)
