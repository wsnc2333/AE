"""Create the project's isolated Python environment without requiring system pip."""
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path


def create_environment(directory):
    python = directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if directory.exists() and not (directory / "pyvenv.cfg").is_file() and any(directory.iterdir()):
        raise RuntimeError(f"Refusing to modify a non-venv directory: {directory}")

    if not python.is_file():
        print(f"Creating {directory} with {sys.executable}", flush=True)
        result = subprocess.run([sys.executable, "-m", "venv", str(directory)],
                                capture_output=True, text=True)
        if result.returncode:
            print((result.stderr or result.stdout).strip(), file=sys.stderr)

    # Ubuntu can ship Python without ensurepip. Also repair interrupted creations
    # where bin/python exists but pip was never installed.
    if not python.is_file() or subprocess.run(
        [str(python), "-I", "-m", "pip", "--version"], capture_output=True
    ).returncode:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        url = f"https://bootstrap.pypa.io/virtualenv/{version}/virtualenv.pyz"
        print(f"Bootstrapping pip with {url}", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp) / "virtualenv.pyz"
            with urllib.request.urlopen(url, timeout=60) as response:
                app.write_bytes(response.read())
            subprocess.run([sys.executable, str(app), "--no-download", "--no-periodic-update",
                            str(directory)], check=True)

    # Never let a failed bootstrap silently install packages into system Python.
    subprocess.run([str(python), "-I", "-c",
                    "import sys, pathlib, pip; "
                    "sys.exit(sys.prefix == sys.base_prefix or "
                    "pathlib.Path(sys.prefix).resolve() != pathlib.Path(sys.argv[1]).resolve() or "
                    "not pathlib.Path(pip.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve()))",
                    str(directory)], check=True)
    subprocess.run([str(python), "-I", "-m", "pip", "--version"], check=True)


if __name__ == "__main__":
    try:
        create_environment(Path(__file__).resolve().parents[1] / ".venv")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Could not prepare .venv: {exc}\n"
                 "Check network access to bootstrap.pypa.io or install the matching python3-venv package.")
