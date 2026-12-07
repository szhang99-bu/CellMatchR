"""Install explicitly selected plugin wheels without modifying the host Python environment."""

from configparser import ConfigParser
from email import policy
from email.parser import BytesParser
from importlib import import_module, metadata, util
from pathlib import Path, PureWindowsPath
import json
import re
import shutil
import stat
import sys
import tempfile
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from filelock import FileLock, Timeout
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

if __package__:
    from .file_paths import write_json_atomically
else:
    from file_paths import write_json_atomically

SLIDE_TOOLS = "cellmatchr.slide_tools.v1"
MAX_PLUGIN_BYTES = 32 * 1024 * 1024
_IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z")
_ENTRY = re.compile(r"([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*):([a-zA-Z_]\w*)\Z", re.ASCII)
_ARCHIVE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
_METADATA_LIMIT = 256 * 1024


def _check_runtime(record):
    python = ".".join(map(str, sys.version_info[:3]))
    if not SpecifierSet(record["python"]).contains(python, prereleases=True):
        raise ValueError(f"This plugin needs Python {record['python']}. CellMatchR uses Python {python}.")
    for item in record["requirements"]:
        requirement = Requirement(item)
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        if requirement.url or requirement.extras:
            raise ValueError(f"Declare a plain host dependency instead of {item}.")
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            raise ValueError(f"The CellMatchR runtime is missing {requirement.name}.") from None
        if not requirement.specifier.contains(installed, prereleases=True):
            raise ValueError(f"The plugin needs {requirement.name}{requirement.specifier}. "
                             f"CellMatchR has {installed}.")


def _wheel_metadata(archive, path):
    info = archive.getinfo(path)
    if info.file_size > _METADATA_LIMIT:
        raise ValueError("Plugin metadata is too large.")
    return archive.read(info)


def _inspect(archive, filename):
    name, version, _, tags = parse_wheel_filename(filename)
    if not _IDENTIFIER.fullmatch(name) or not tags.intersection(sys_tags()) or any(
        tag.abi != "none" or tag.platform != "any" for tag in tags
    ):
        raise ValueError("Choose a pure Python plugin wheel compatible with this CellMatchR runtime.")
    module_name = name.replace("-", "_")
    info_folder = f"{module_name}-{version}.dist-info"
    infos = archive.infolist()
    if sum(info.file_size for info in infos) > MAX_PLUGIN_BYTES or len(infos) > 4096:
        raise ValueError("Plugin wheels must contain code and small resources. Store data and models separately.")
    occupied, members = set(), set()
    for info in infos:
        path = info.filename.rstrip("/")
        parts = path.split("/")
        key = path.casefold()
        if (parts[0] not in (module_name, info_folder)
                or any(not _ARCHIVE_PART.fullmatch(part) or part.endswith(".")
                       or PureWindowsPath(part).is_reserved() for part in parts)
                or key in occupied or stat.S_ISLNK(info.external_attr >> 16)
                or info.flag_bits & 1
                or path.lower().endswith((".pth", ".pyc", ".exe", ".dll", ".dylib", ".pyd", ".so"))):
            raise ValueError("The wheel contains files outside the supported plugin layout.")
        occupied.add(key)
        if not info.is_dir():
            members.add(path)
    if f"{module_name}/__init__.py" not in members:
        raise ValueError("The plugin must contain a Python package with the same name as the wheel.")

    parser = BytesParser(policy=policy.default)
    wheel = parser.parsebytes(_wheel_metadata(archive, f"{info_folder}/WHEEL"))
    if wheel.get("Wheel-Version") != "1.0" or wheel.get("Root-Is-Purelib", "").lower() != "true":
        raise ValueError("This wheel does not declare a supported pure Python layout.")
    details = parser.parsebytes(_wheel_metadata(archive, f"{info_folder}/METADATA"))
    if (canonicalize_name(details.get("Name", "")) != name
            or Version(details.get("Version", "")) != version):
        raise ValueError("The plugin name or version disagrees with the wheel filename.")
    entries = ConfigParser(interpolation=None)
    entries.read_string(_wheel_metadata(archive, f"{info_folder}/entry_points.txt").decode("utf-8"))
    if entries.sections() != [SLIDE_TOOLS] or list(entries[SLIDE_TOOLS]) != [name]:
        raise ValueError(f"Declare one entry named {name} in [{SLIDE_TOOLS}].")
    entry = entries[SLIDE_TOOLS][name]
    target = _ENTRY.fullmatch(entry)
    if target is None or target[1].split(".")[0] != module_name:
        raise ValueError("The entry point must refer to a callable inside the plugin package.")
    module_path = target[1].replace(".", "/")
    if not ({module_path + ".py", module_path + "/__init__.py"} & members):
        raise ValueError("The entry point module is absent from the wheel.")
    display_name = details["Name"].replace("_", " ").replace("-", " ")
    return {"id": name, "name": display_name, "version": str(version), "entry": entry,
            "python": details.get("Requires-Python", ""),
            "requirements": details.get_all("Requires-Dist", []),
            "summary": details.get("Summary", "")}


def _valid_record(name, record):
    if (not isinstance(record, dict) or record.get("id") != name or not _IDENTIFIER.fullmatch(name)
            or any(not isinstance(record.get(key), str)
                   for key in ("name", "payload", "version", "entry", "summary", "python"))
            or not re.fullmatch(r"[0-9a-f]{32}", record["payload"])
            or type(record.get("enabled")) is not bool
            or not isinstance(record.get("requirements"), list)
            or any(not isinstance(item, str) for item in record["requirements"])):
        return False
    target = _ENTRY.fullmatch(record["entry"])
    if target is None or target[1].split(".")[0] != name.replace("-", "_"):
        return False
    try:
        Version(record["version"])
        SpecifierSet(record["python"])
        for item in record["requirements"]:
            Requirement(item)
    except ValueError:
        return False
    return True


class PluginStore:
    """User-level registry. Readers and mutations see one complete revision at a time."""

    def __init__(self, directory=None):
        self.root = Path(directory) if directory is not None else Path.home() / ".cellmatchr" / "plugins"
        self.index = self.root / "installed.json"
        self.payloads = self.root / "payloads"

    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        return FileLock(self.root / ".registry.lock", timeout=3)

    def _read(self):
        try:
            records = json.loads(self.index.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(records, dict) or any(
            not _valid_record(name, record)
            or ("previous" in record and (not _valid_record(name, record["previous"])
                                         or "previous" in record["previous"]))
            for name, record in records.items()
        ):
            raise ValueError("The CellMatchR plugin registry is invalid.")
        return records

    def installed(self):
        return sorted(self._read().values(), key=lambda record: record["id"])

    def _commit(self, records):
        write_json_atomically(self.index, records)
        self._prune(records)

    def _prune(self, records):
        keep = {record["payload"] for record in records.values()}
        keep.update(record["previous"]["payload"] for record in records.values() if "previous" in record)
        for folder in self.payloads.glob("*"):
            if folder.name not in keep and re.fullmatch(r"[0-9a-f]{32}", folder.name):
                shutil.rmtree(folder, ignore_errors=True)

    def install(self, wheel, *, update_id=None):
        path = Path(wheel)
        if path.stat().st_size > MAX_PLUGIN_BYTES:
            raise ValueError("Plugin wheels must contain code and small resources. Store data and models separately.")
        try:
            with self._lock(), ZipFile(path) as archive:
                record = _inspect(archive, path.name)
                _check_runtime(record)
                records = self._read()
                name = record["id"]
                previous = records.get(name)
                if update_id is None and previous:
                    raise ValueError("This plugin is already installed. Select it and choose Update.")
                if update_id is not None and (name != update_id or not previous):
                    raise ValueError("The wheel must belong to the selected installed plugin.")
                if previous and Version(record["version"]) <= Version(previous["version"]):
                    raise ValueError("Choose a newer version of this plugin.")
                record.update(payload=uuid4().hex, enabled=bool(previous and previous["enabled"]))
                if previous:
                    record["previous"] = {key: value for key, value in previous.items() if key != "previous"}
                destination = self.payloads / record["payload"]
                try:
                    for info in archive.infolist():
                        if info.is_dir():
                            continue
                        target = destination.joinpath(*info.filename.split("/"))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(info) as source, target.open("xb") as sink:
                            shutil.copyfileobj(source, sink)
                    records[name] = record
                    write_json_atomically(self.index, records)
                except BaseException:
                    shutil.rmtree(destination, ignore_errors=True)
                    raise
                self._prune(records)
                return record
        except (BadZipFile, KeyError) as exc:
            raise ValueError(f"The file is missing valid plugin wheel metadata. {exc}") from exc
        except Timeout as exc:
            raise ValueError("The plugin manager is busy. Try again after the current operation.") from exc

    def set_enabled(self, plugin_id, enabled):
        with self._lock():
            records = self._read()
            record = records[plugin_id]
            if enabled:
                _check_runtime(record)
            record["enabled"] = enabled
            self._commit(records)

    def restore_previous(self, plugin_id):
        with self._lock():
            records = self._read()
            record = records[plugin_id]
            previous = record.get("previous")
            if previous is None:
                raise ValueError("There is no previous version to restore.")
            _check_runtime(previous)
            records[plugin_id] = {**previous, "enabled": record["enabled"]}
            self._commit(records)

    def uninstall(self, plugin_id):
        with self._lock():
            records = self._read()
            del records[plugin_id]
            self._commit(records)

    def snapshot(self, plugin_id, directory, *, expected_payload):
        """Keep the running converter independent from later installs and removals."""
        with self._lock():
            record = self._read().get(plugin_id)
            if record is None or not record["enabled"]:
                raise ValueError("This plugin is no longer enabled. Check Plugin Manager.")
            if record["payload"] != expected_payload:
                raise ValueError("Restart the Slide Scanner converter to load the updated plugin.")
            _check_runtime(record)
            destination = Path(directory) / record["payload"]
            try:
                shutil.copytree(self.payloads / record["payload"], destination)
            except BaseException:
                shutil.rmtree(destination, ignore_errors=True)
                raise
            return record, destination


class PluginSession:
    def __init__(self, store):
        self.store = store
        self.records = {record["id"]: record for record in store.installed() if record["enabled"]}
        self._temp = None
        self._loaded = {}

    def factory(self, plugin_id):
        if plugin_id not in self._loaded:
            if self._temp is None:
                self._temp = tempfile.TemporaryDirectory(prefix="cellmatchr-plugins-")
            record, folder = self.store.snapshot(
                plugin_id, self._temp.name, expected_payload=self.records[plugin_id]["payload"])
            target, attribute = record["entry"].split(":")
            package = target.split(".")[0]
            try:
                if util.find_spec(package) is not None:
                    raise ValueError(f"{package} is already importable in the CellMatchR runtime. "
                                     "Use the managed plugin release in a clean runtime.")
                init = folder / package / "__init__.py"
                spec = util.spec_from_file_location(package, init, submodule_search_locations=[str(init.parent)])
                module = util.module_from_spec(spec)
                sys.modules[package] = module
                try:
                    spec.loader.exec_module(module)
                    factory = getattr(import_module(target), attribute)
                    if not callable(factory):
                        raise ValueError("The plugin entry point is not callable.")
                except BaseException:
                    for name in tuple(sys.modules):
                        if name == package or name.startswith(package + "."):
                            sys.modules.pop(name, None)
                    raise
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self._loaded[plugin_id] = (record, factory)
        return self._loaded[plugin_id]
