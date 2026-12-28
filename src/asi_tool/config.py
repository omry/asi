from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from difflib import get_close_matches
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from omegaconf import MISSING, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from yaml import YAMLError

from ._version import __version__ as ASI_VERSION

from .agent_configs import (
    AgentConfigs,
    AgentInstructions,
    AntigravityAgentConfig,
    AntigravityHookMatcher,
    AntigravityHooks,
    AntigravityRequires,
    AntigravitySkillCommandHook,
    ClaudeAgentConfig,
    ClaudeHook,
    ClaudeHookMatcher,
    ClaudeHooks,
    ClaudeRequires,
    CodexAgentConfig,
    CodexHookMatcher,
    CodexHooks,
    CodexRequires,
    CodexSkillCommandHook,
    GeminiAgentConfig,
    GeminiHookMatcher,
    GeminiHooks,
    GeminiRequires,
    GeminiSkillCommandHook,
    materialize_antigravity_hooks,
    materialize_claude_hooks,
    materialize_codex_hooks,
    materialize_gemini_hooks,
)


CONFIG_FILE_NAME = "asi.yaml"
LEGACY_CONFIG_FILE_NAME = "agent-skill-installer.yaml"
CONFIG_FILE_NAMES = (CONFIG_FILE_NAME, LEGACY_CONFIG_FILE_NAME)


class InstallerConfigError(Exception):
    pass


@dataclass
class PackageContext:
    version: str = ""


@dataclass
class AsiContext:
    requires: str | None = None


@dataclass
class ExternalWheelCopy:
    wheel_path: str = MISSING
    skill_path: str = MISSING
    executable: bool = False
    replace: bool = False


@dataclass
class ExternalWheelSource:
    package: str = MISSING
    editable: str | None = None
    copies: list[ExternalWheelCopy] = field(default_factory=list)


@dataclass
class PayloadFiles:
    include: list[str] = field(default_factory=lambda: ["**"])
    exclude: list[str] = field(default_factory=list)


@dataclass
class InstallerRoot:
    version: int = 1
    payload: PayloadFiles = field(default_factory=PayloadFiles)
    shared: dict[str, Any] = field(default_factory=dict)
    external_wheels: list[ExternalWheelSource] = field(default_factory=list)
    agents: AgentConfigs = field(default_factory=AgentConfigs)


@dataclass
class InstallerConfig:
    asi: AsiContext = field(default_factory=AsiContext)
    installer: InstallerRoot = field(default_factory=InstallerRoot)
    package: PackageContext = field(default_factory=PackageContext)


def _display_path(path: Path | str) -> str:
    return str(path)


def _format_config_error(path: Path | str, error: Exception) -> str:
    return f"syntax error in remote {_display_path(path)}: {error}"


def read_installer_config_text(source) -> str:
    """Read metadata text and normalize filesystem and decoding failures."""
    try:
        return source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise InstallerConfigError(
            f"failed to read {_display_path(source)}: {error}"
        ) from error


def _optional_inner(annotation: object) -> object:
    origin = get_origin(annotation)
    if origin not in (UnionType, Union):
        return annotation
    args = [arg for arg in get_args(annotation) if arg is not type(None)]
    return args[0] if len(args) == 1 else annotation


def _unexpected_field_message(path: str, key: str, allowed: set[str]) -> str:
    message = f"unexpected field in {path}.{key}"
    suggestions = get_close_matches(key, sorted(allowed), n=1)
    if suggestions:
        message += f"; did you mean {suggestions[0]}?"
    return message


def _validate_unknown_fields(
    value: object,
    annotation: object,
    path: str,
) -> None:
    annotation = _optional_inner(annotation)
    if annotation is Any or value is None:
        return

    origin = get_origin(annotation)
    if origin is list:
        item_type = get_args(annotation)[0] if get_args(annotation) else Any
        if isinstance(value, list):
            for index, item in enumerate(value):
                _validate_unknown_fields(item, item_type, f"{path}[{index}]")
        return
    if origin is dict:
        item_type = get_args(annotation)[1] if len(get_args(annotation)) > 1 else Any
        if isinstance(value, dict):
            for key, item in value.items():
                _validate_unknown_fields(item, item_type, f"{path}.{key}")
        return

    if not is_dataclass(annotation) or not isinstance(value, dict):
        return

    hints = get_type_hints(annotation)
    allowed = {field.name for field in fields(annotation)}
    for key, item in value.items():
        if key not in allowed:
            raise InstallerConfigError(_unexpected_field_message(path, key, allowed))
        _validate_unknown_fields(item, hints.get(key, Any), f"{path}.{key}")


def _validate_supported_versions(
    config: InstallerConfig,
    path: Path | str,
    *,
    asi_version: str,
) -> None:
    requirement = config.asi.requires
    if requirement is not None:
        try:
            specifier = SpecifierSet(requirement)
            installed = Version(asi_version)
        except (InvalidSpecifier, InvalidVersion) as error:
            raise InstallerConfigError(
                f"invalid asi.requires in {_display_path(path)}: {requirement!r}"
            ) from error
        if not specifier:
            raise InstallerConfigError(
                f"asi.requires in {_display_path(path)} must not be empty"
            )
        if installed not in specifier:
            raise InstallerConfigError(
                f"ASI {installed} does not satisfy asi.requires {requirement!r} "
                f"in {_display_path(path)}"
            )
    if config.installer.version != 1:
        raise InstallerConfigError(
            f"unsupported installer.version in {_display_path(path)}: "
            f"{config.installer.version}; supported versions: 1"
        )
    agents = config.installer.agents
    if agents.codex is not None and agents.codex.version != 1:
        raise InstallerConfigError(
            f"unsupported installer.agents.codex.version in {_display_path(path)}: "
            f"{agents.codex.version}; supported versions: 1"
        )
    if agents.claude is not None and agents.claude.version != 1:
        raise InstallerConfigError(
            f"unsupported installer.agents.claude.version in {_display_path(path)}: "
            f"{agents.claude.version}; supported versions: 1"
        )
    if agents.gemini is not None and agents.gemini.version != 1:
        raise InstallerConfigError(
            f"unsupported installer.agents.gemini.version in {_display_path(path)}: "
            f"{agents.gemini.version}; supported versions: 1"
        )
    if agents.antigravity is not None and agents.antigravity.version != 1:
        raise InstallerConfigError(
            f"unsupported installer.agents.antigravity.version in {_display_path(path)}: "
            f"{agents.antigravity.version}; supported versions: 1"
        )


def _build_config(
    loaded: Any,
    source: Path | str,
    schema_type: type[InstallerConfig],
    *,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig:
    try:
        if schema_type is InstallerConfig and package_version is not None:
            context = OmegaConf.create({"package": {"version": package_version}})
            loaded = OmegaConf.merge(context, loaded)
        OmegaConf.resolve(loaded)
        resolved = OmegaConf.to_container(loaded, resolve=True)
        try:
            _validate_unknown_fields(resolved, schema_type, "config")
        except InstallerConfigError as error:
            raise InstallerConfigError(_format_config_error(source, error)) from error
        schema = OmegaConf.structured(schema_type)
        merged = OmegaConf.merge(schema, loaded)
        OmegaConf.resolve(merged)
        config = OmegaConf.to_object(merged)
    except OmegaConfBaseException as error:
        raise InstallerConfigError(_format_config_error(source, error)) from error
    except OSError as error:
        raise InstallerConfigError(f"failed to read {_display_path(source)}: {error}") from error

    assert isinstance(config, schema_type)
    if isinstance(config, InstallerConfig):
        agents = config.installer.agents
        if agents.codex is not None:
            materialize_codex_hooks(agents.codex)
        if agents.claude is not None:
            materialize_claude_hooks(agents.claude)
        if agents.gemini is not None:
            materialize_gemini_hooks(agents.gemini)
        if agents.antigravity is not None:
            materialize_antigravity_hooks(agents.antigravity)
        _validate_supported_versions(config, source, asi_version=asi_version)
    return config


def _build_installer_config(
    loaded: Any,
    source: Path | str,
    *,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig:
    config = _build_config(
        loaded,
        source,
        InstallerConfig,
        package_version=package_version,
        asi_version=asi_version,
    )
    assert isinstance(config, InstallerConfig)
    return config


def load_installer_config(
    path: Path | str,
    *,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig:
    source = Path(path)
    try:
        loaded = OmegaConf.load(source)
    except (OmegaConfBaseException, YAMLError) as error:
        raise InstallerConfigError(_format_config_error(source, error)) from error
    except OSError as error:
        raise InstallerConfigError(f"failed to read {_display_path(source)}: {error}") from error
    return _build_installer_config(
        loaded,
        source,
        package_version=package_version,
        asi_version=asi_version,
    )


def load_installer_config_text(
    text: str,
    *,
    source: Path | str = CONFIG_FILE_NAME,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig:
    try:
        loaded = OmegaConf.create(text)
    except (OmegaConfBaseException, YAMLError) as error:
        raise InstallerConfigError(_format_config_error(source, error)) from error
    config = _build_config(
        loaded,
        source,
        InstallerConfig,
        package_version=package_version,
        asi_version=asi_version,
    )
    assert isinstance(config, InstallerConfig)
    return config


def load_installer_config_candidates(
    candidates: list[tuple[Path | str, str]],
    *,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig:
    """Load canonical and legacy metadata, rejecting conflicting duplicates."""
    if not candidates:
        raise InstallerConfigError("no installer metadata was provided")
    loaded = [
        (
            source,
            load_installer_config_text(
                text,
                source=source,
                package_version=package_version,
                asi_version=asi_version,
            ),
        )
        for source, text in candidates
    ]
    first_source, first_config = loaded[0]
    for source, config in loaded[1:]:
        if config != first_config:
            raise InstallerConfigError(
                "conflicting installer metadata files: "
                f"{first_source} and {source}; keep only one or make them equivalent"
            )
    return first_config


def load_installer_config_from_directory(
    directory: Path,
    *,
    package_version: str | None = None,
    asi_version: str = ASI_VERSION,
) -> InstallerConfig | None:
    """Load ``asi.yaml`` or its legacy filename from a skill directory."""
    candidates = [
        (directory / name, read_installer_config_text(directory / name))
        for name in CONFIG_FILE_NAMES
        if (directory / name).is_file()
    ]
    if not candidates:
        return None
    return load_installer_config_candidates(
        candidates,
        package_version=package_version,
        asi_version=asi_version,
    )
