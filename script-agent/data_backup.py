"""Export and restore the durable configuration of a stopped standalone service."""

import argparse
import fcntl
import json
import os
import re
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile
from zlib import error as ZlibError

import automatic_home
import script_bindings
import home_profile
from alias_admin import KINDS
from instructions import LIMIT, MAX_SKILLS, NAME
from providers import ProviderConfig, wyoming_request_id


FORMAT = b"script-agent-settings-v1"
MAX_ARCHIVE = 8 * 1024 * 1024
TOP_LEVEL = {script_bindings.FILE: script_bindings.LIMIT,
             "assist-script-routing.json": 128, automatic_home.FILE: home_profile.LIMIT, home_profile.FILE: home_profile.LIMIT, "providers.json": 65536, "alias-chat.json": 65536, "overrides.yaml": 4194304}
POLICY = "alias-chat.json"
WYOMING_MARKER = ".wyoming-setup.json"
WYOMING_COMMENT = b"wyoming-setup="


def file_limit(name):
    if name in TOP_LEVEL:
        return TOP_LEVEL[name]
    if name == "instructions/AGENT.md":
        return LIMIT
    prefix, _, filename = name.rpartition("/")
    if prefix == "instructions/skills" and filename.endswith(".md") and NAME.fullmatch(filename[:-3]):
        return LIMIT
    raise ValueError("Unexpected configuration file")


@contextmanager
def open_directory(path, parent_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_regular(path, limit, parent_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("Invalid configuration file")
        yield stream


def read_file(files, name, filename, directory):
    limit = file_limit(name)
    try:
        with open_regular(filename, limit, directory) as stream:
            data = stream.read(limit + 1)
    except FileNotFoundError:
        return
    if len(data) > limit:
        raise ValueError("Oversized configuration file")
    files[name] = data


def read_settings(directory):
    files = {}
    for name in TOP_LEVEL:
        read_file(files, name, name, directory)
    try:
        with open_directory("instructions", directory) as instruction_dir:
            read_file(files, "instructions/AGENT.md", "AGENT.md", instruction_dir)
            try:
                with open_directory("skills", instruction_dir) as skills:
                    names = [name for name in os.listdir(skills)
                             if name.endswith(".md") and NAME.fullmatch(name[:-3])]
                    if len(names) > MAX_SKILLS:
                        raise ValueError("Too many instruction skills")
                    for name in names:
                        read_file(files, f"instructions/skills/{name}", name, skills)
            except FileNotFoundError:
                pass
    except FileNotFoundError:
        pass
    return files


def safe_settings(files):
    if script_bindings.FILE in files:
        script_bindings.parse(files[script_bindings.FILE])
    if "assist-script-routing.json" in files and json.loads(files["assist-script-routing.json"]) != {"scripts": True}:
        raise ValueError("Invalid script routing marker.")
    if automatic_home.FILE in files:
        automatic_home.validate(json.loads(files[automatic_home.FILE]))
    if home_profile.FILE in files:
        home_profile.validate(json.loads(files[home_profile.FILE]))
    if "providers.json" in files:
        config = ProviderConfig.parse(json.loads(files["providers.json"]))
        profiles = config.with_file_credentials({}).public()
        serialized = json.dumps(profiles, ensure_ascii=False, separators=(",", ":"))
        if len(serialized) > 16384:
            raise ValueError("Oversized provider configuration")
        files["providers.json"] = serialized.encode()
    policy = json.loads(files.get(POLICY, b"[]"))
    if not isinstance(policy, list):
        raise ValueError("Invalid alias catalog policy")
    for item in policy:
        kind, _, key = item.partition(":") if isinstance(item, str) else ("", "", "")
        if kind not in KINDS or not key.strip():
            raise ValueError("Invalid alias catalog policy")
    files.setdefault(POLICY, b"[]\n")
    return files


def validated_wyoming_marker(data):
    if not re.fullmatch(rb'"[0-9a-f]{32}"', data):
        raise ValueError("Invalid Wyoming setup marker")
    return data


def backup(directory, archive):
    with open_directory(directory) as data:
        fcntl.flock(data, fcntl.LOCK_SH)
        files = safe_settings(read_settings(data))
        marker = None
        if "providers.json" in files:
            try:
                with open_regular(WYOMING_MARKER, 65536, data) as stream:
                    marker = json.dumps(wyoming_request_id(json.load(stream))).encode()
            except FileNotFoundError:
                pass
    with tempfile.NamedTemporaryFile(dir=archive.parent, prefix=".backup-") as staged:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as snapshot:
            snapshot.comment = FORMAT
            for name, value in sorted(files.items()):
                snapshot.writestr(name, value)
            if marker:
                # Older v1 readers reject new file names but ignore member comments.
                snapshot.getinfo("providers.json").comment = WYOMING_COMMENT + marker
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, archive)


def validated_archive(archive):
    with open_regular(archive, MAX_ARCHIVE) as stream, ZipFile(stream) as snapshot:
        members = snapshot.infolist()
        if snapshot.comment != FORMAT or len(members) > len(TOP_LEVEL) + 1 + MAX_SKILLS:
            raise ValueError("Unsupported backup")
        files = {}
        for member in members:
            name = member.filename
            mode = stat.S_IFMT(member.external_attr >> 16)
            if (name != member.orig_filename or name in files or mode not in (0, stat.S_IFREG)
                    or member.file_size > file_limit(name)):
                raise ValueError("Invalid backup entry")
            with snapshot.open(member) as entry:
                files[name] = entry.read(member.file_size + 1)
            if len(files[name]) != member.file_size:
                raise ValueError("Incomplete backup entry")
            if name == "providers.json" and member.comment.startswith(WYOMING_COMMENT):
                files[WYOMING_MARKER] = validated_wyoming_marker(member.comment[len(WYOMING_COMMENT):])
        if POLICY not in files:
            raise ValueError("Backup is missing its alias catalog policy")
        return safe_settings(files)


def restore(directory, archive):
    files = validated_archive(archive)
    with open_directory(directory) as data:
        fcntl.flock(data, fcntl.LOCK_EX)
        if os.listdir(data):
            raise FileExistsError("Restore requires an empty data directory")
        with tempfile.TemporaryDirectory(dir=directory, prefix=".restore-") as staging:
            staged = Path(staging)
            for name, value in files.items():
                path = staged / name
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                path.write_bytes(value)
            moved = []
            try:
                for path in staged.iterdir():
                    os.rename(path, path.name, dst_dir_fd=data)
                    moved.append(path)
            except OSError:
                for path in reversed(moved):
                    os.rename(path.name, path, src_dir_fd=data)
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("backup", "restore"))
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.command == "backup":
            backup(args.data_dir, args.archive)
        else:
            restore(args.data_dir, args.archive)
    except FileExistsError:
        print("Destination exists. Use a new backup file or empty data directory.", file=sys.stderr)
        return 1
    except (OSError, ValueError, BadZipFile, RuntimeError, ZlibError):
        # Exceptions can contain private paths, profile values, or archive metadata.
        print("Invalid or unreadable settings or backup.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
