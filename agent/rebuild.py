"""Build and verify a standalone add-on ZIP without replacing the distributed asset."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ADDON = HERE.parent / "anatomy_gen"
OUTPUT = HERE / "output"
TEMP = HERE / "tmp"
STEPS = ("source", "fit", "bind", "export", "package")


def package(run, asset):
    """Test the exact files that will go into the installable archive."""
    if not asset.is_file():
        raise FileNotFoundError(f"Missing asset {asset}. Run the export step first.")
    with tempfile.TemporaryDirectory(dir=TEMP) as directory:
        root = Path(directory)
        target = root / ADDON.name
        for source in [*sorted(ADDON.rglob("*.py")), ADDON / "assets" / "CREDITS.md"]:
            dest = target / source.relative_to(ADDON)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        shutil.copyfile(asset, target / "assets" / "anatomy.blend")
        run("verify_addon", "--candidate", str(root))
        archive = root / "anatomy_gen.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            for f in sorted(target.rglob("*")):
                if f.is_file() and f.suffix in {".py", ".blend", ".md"}:
                    bundle.write(f, f.relative_to(root))
        archive.replace(OUTPUT / archive.name)
        print("Verified package", OUTPUT / archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender", help="Blender executable or command on PATH")
    parser.add_argument("--from-step", choices=STEPS, default="source", help="Resume from a local build")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--original", action="store_true", help="Keep the original topology for development")
    mode.add_argument("--cached-only", action="store_true", help="Require a complete local retopology cache")
    mode.add_argument("--addon-only", action="store_true", help="Test and zip the distributed add-on with its existing asset")
    args = parser.parse_args()
    exe = shutil.which(args.blender)
    if not exe:
        parser.error("Blender was not found. Pass --blender followed by the executable path.")
    TEMP.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(TEMP), TMP=str(TEMP), TMPDIR=str(TEMP), PYTHONDONTWRITEBYTECODE="1")

    def run(script, *flags):
        print(f"Running {script}.py", flush=True)
        command = [exe, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                   "--python", str(HERE / "scripts" / (script + ".py"))]
        subprocess.run(command + (["--", *flags] if flags else []), env=env, check=True)

    if args.addon_only:
        package(run, ADDON / "assets" / "anatomy.blend")
        return
    stages = STEPS[STEPS.index(args.from_step):]
    if "source" in stages:
        run("prepare_source")
    if "fit" in stages:
        options = ["--original"] if args.original else ["--cached-only"] if args.cached_only else []
        run("build", "--proportioned", *options)
    if "bind" in stages:
        run("bind")
    if "export" in stages:
        run("export_asset")
    package(run, OUTPUT / "anatomy.blend")


if __name__ == "__main__":
    main()
