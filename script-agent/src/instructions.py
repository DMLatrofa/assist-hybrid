"""Administrator-owned bounded instruction files, accessed without following links."""
import os
import re
import stat
from pathlib import Path

LIMIT = 8192
MAX_SKILLS = 64
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")


class Instructions:
    def __init__(self, root: Path):
        self.root = root

    def _directory(self, skills=False, create=False):
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        if not skills:
            return fd
        try:
            if create:
                try:
                    os.mkdir("skills", 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            return os.open("skills", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        finally:
            os.close(fd)

    def _name(self, name):
        if name == "AGENT":
            return False, "AGENT.md"
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError("Invalid skill name")
        return True, name + ".md"

    def read(self, name):
        skills, filename = self._name(name)
        try:
            directory = self._directory(skills)
        except FileNotFoundError:
            return ""
        try:
            try:
                fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            except FileNotFoundError:
                return ""
            with os.fdopen(fd, "rb") as f:
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ValueError("Not a regular file")
                data = f.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise ValueError("Instruction file too large")
            return data.decode("utf-8")
        finally:
            os.close(directory)

    def names(self):
        try:
            directory = self._directory(True)
        except FileNotFoundError:
            return []
        try:
            return sorted(n[:-3] for n in os.listdir(directory)
                          if n.endswith(".md") and NAME.fullmatch(n[:-3]))[:MAX_SKILLS]
        finally:
            os.close(directory)

    def write(self, name, content):
        import secrets
        skills, filename = self._name(name)
        if not isinstance(content, str) or len(content.encode()) > LIMIT:
            raise ValueError("Instruction file too large")
        directory = self._directory(skills, True)
        tmp = ".edit-" + secrets.token_hex(12)
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            with os.fdopen(fd, "wb") as f:
                f.write(content.encode())
            os.replace(tmp, filename, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            try:
                os.unlink(tmp, dir_fd=directory)
            except FileNotFoundError:
                pass
            os.close(directory)

    def initialize(self):
        """Create a default instruction file without replacing administrator edits."""
        directory = self._directory(create=True)
        try:
            try:
                fd = os.open("AGENT.md", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=directory)
            except FileExistsError:
                return
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("Rispondi nella lingua dell'utente con frasi brevi e chiare.\n"
                        "Chiedi un chiarimento quando la richiesta è ambigua.\n"
                        "Le istruzioni conversazionali non autorizzano azioni o destinazioni.\n")
        finally:
            os.close(directory)

    def context(self, text):
        """Ignore unreadable guidance at runtime; the editor reports file errors."""
        def safe_read(name):
            try:
                return self.read(name)
            except (OSError, ValueError, UnicodeError):
                return ""

        parts = [safe_read("AGENT")[:2000]]
        words = set(re.findall(r"\w+", text.casefold()))
        try:
            names = self.names()
        except (OSError, ValueError, UnicodeError):
            names = []
        for name in names:
            if set(re.split(r"[_-]", name)) <= words:
                parts.append(safe_read(name)[:1500])
                if sum(map(len, parts)) >= 4000:
                    break
        return "\n".join(parts)[:4000]
