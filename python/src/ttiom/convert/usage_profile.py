# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert usage-profile: put a Usage Profile into a finished Model Directory as usage-profile.shipped, its
manifest entry added or replaced, without rebuilding anything else (build cannot: its plan hash covers the copies).
A shared step: the Model comes from the manifest's model, and it runs for a Model whose rules list the usage-profile
role. The profile is checked against the Model's layers, experts and k before anything changes. The old profile is
kept aside while the new one is copied in and the directory checked against the new manifest's temporary (the profile
hashed); the manifest is then renamed. A failure restores the old profile and leaves the old manifest.json, so the
directory is as it was."""

import argparse
import os
import shutil
from pathlib import Path

from ttiom import paths
from ttiom.convert import registry, step, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import PROFILE_FILE
from ttiom.convert.step import MANIFEST_TMP, BuildError
from ttiom.ref import usage_profile

ROLE = "usage-profile"


def install(
    model_dir: Path | str, profile: Path | str, shape: verify.ModelShape | None = None, k: int | None = None
) -> dict:
    """Copy `profile` into model_dir as usage-profile.shipped and list it in manifest.json; returns its entry.
    shape, k: None for the manifest's Model's (its rules' shape and profile_k). Raises BuildError naming the cause;
    then the directory is as it was."""
    model_dir, profile = Path(model_dir), Path(profile)
    manifest_path = model_dir / verify.MANIFEST
    if not manifest_path.is_file():
        raise BuildError(f"{model_dir}: no {verify.MANIFEST}: usage-profile adds to a finished Model Directory")
    try:
        manifest = verify._read_manifest(manifest_path)
    except verify.VerifyError as e:
        raise BuildError(str(e)) from e
    rules = registry.by_manifest_name(manifest.get("model"))
    if rules is None:
        raise BuildError(f"{verify.MANIFEST}: model {manifest.get('model')!r} is no known Model")
    role = next((f for f in rules.files if f.role == ROLE), None)
    if role is None:
        raise BuildError(f"{rules.manifest_name} has no {ROLE} file")
    shape = rules.shape if shape is None else shape
    k = rules.profile_k if k is None else k
    try:
        found = usage_profile.check(profile, shape.layers, shape.experts)
    except (OSError, ValueError) as e:
        raise BuildError(f"{profile}: not a Usage Profile of {rules.manifest_name}'s shape: {e}") from e
    # check() passes rows beyond `layers` (the Drafter's); the Model Directory's profile has exactly the Model's.
    if len(found.counts) != shape.layers:
        what = f"{len(found.counts)} layers, not {shape.layers}"
        raise BuildError(f"{profile}: not a Usage Profile of {rules.manifest_name}'s shape: {what}")
    if found.k != k:
        raise BuildError(f"{profile}: k {found.k}, but {rules.manifest_name} routes {k} experts per token")
    target = model_dir / role.name
    tmp = target.with_name(target.name + ".tmp")
    old = target.with_name(target.name + ".old")
    shutil.copyfile(profile, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    had_old = target.exists()
    if had_old:
        os.replace(target, old)
    os.replace(tmp, target)
    try:
        entry, new = _entry_and_manifest(manifest, role, target, profile)
        manifest_tmp = model_dir / MANIFEST_TMP
        step.write_synced(manifest_tmp, step.dumps(new))
        try:
            verify.full_check(model_dir, manifest=manifest_tmp, shape=shape, files={PROFILE_FILE})
        except verify.VerifyError as e:
            manifest_tmp.unlink()
            raise BuildError(f"{e}; {verify.MANIFEST} is unchanged") from e
        os.replace(manifest_tmp, manifest_path)
    except BaseException:
        (model_dir / MANIFEST_TMP).unlink(missing_ok=True)
        if had_old:
            os.replace(old, target)
        else:
            target.unlink()
        raise
    if had_old:
        old.unlink()
    fd = os.open(model_dir, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return entry


def _entry_and_manifest(manifest: dict, role, target: Path, profile: Path) -> tuple[dict, dict]:
    """The profile's manifest entry, and the manifest with it added or replaced in place."""
    digest = cs_file(target).hex()
    size = target.stat().st_size
    entry = {
        "name": role.name,
        "role": role.role,
        "format": role.format,
        "version": [role.major, role.minor],
        "size": size,
        "checksum": digest,
        "covers": "file",
        "sources": [{"name": profile.name, "size": size, "checksum": digest}],
    }
    files = list(manifest["files"])
    at = next((i for i, f in enumerate(files) if f.get("name") == role.name), None)
    if at is None:
        files.append(entry)
    else:
        files[at] = entry
    return entry, {**manifest, "files": files}


# ttiom-convert usage-profile.


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = f"put a Usage Profile into a finished Model Directory as {PROFILE_FILE} and list it in its manifest"
    parser = subparsers.add_parser("usage-profile", help=text, description=text)
    parser.add_argument("--model-dir", type=Path, help="default: $TTIOM_MODEL_DIR")
    parser.add_argument("--profile", type=Path, required=True, help="the profile to install, e.g. the committed one")
    return parser


def run(args: argparse.Namespace) -> int:
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    entry = install(model_dir, args.profile)
    print(f"{model_dir / entry['name']}: {entry['size']} B, checksum {entry['checksum']}; {verify.MANIFEST} updated")
    return 0
