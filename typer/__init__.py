"""Minimal Typer-like interface backed by Click for local CLI usage."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Tuple

import click

__all__ = [
    "Typer",
    "Option",
    "Argument",
    "echo",
    "BadParameter",
]

BadParameter = click.BadParameter

def echo(message: str) -> None:
    click.echo(message)


class _Option:
    def __init__(self, default: Any, names: Tuple[str, ...], help_text: str | None):
        self.default = default
        self.names = names or tuple()
        self.help = help_text


class _Argument:
    def __init__(self, default: Any, name: str | None):
        self.default = default
        self.name = name


def Option(default: Any = ..., *names: str, help: str | None = None) -> _Option:
    return _Option(default, tuple(names), help)


def Argument(default: Any = ..., *, name: str | None = None) -> _Argument:
    return _Argument(default, name)


class Typer:
    def __init__(self, *, help: str | None = None, name: str | None = None):
        self._app = click.Group(help=help, name=name)

    def command(self, *args, **kwargs):
        def decorator(func: Callable):
            cmd = self._build_command(func, *args, **kwargs)
            self._app.add_command(cmd)
            return func

        return decorator

    def __call__(self, *args, **kwargs) -> None:
        self._app(*args, **kwargs)

    @property
    def name(self) -> str | None:
        return self._app.name

    def main(self, *args, **kwargs):
        return self._app.main(*args, **kwargs)

    def _build_command(self, func: Callable, *args, **kwargs) -> click.Command:
        params: list[click.Parameter] = []
        signature = inspect.signature(func)
        for name, param in signature.parameters.items():
            default = param.default
            annotation = param.annotation
            if annotation is inspect.Signature.empty:
                annotation = str
            click_type = self._map_type(annotation)
            if isinstance(default, _Option):
                names = default.names or (f"--{name.replace('_', '-')}" ,)
                required = default.default is ...
                option = click.Option(
                    names,
                    help=default.help,
                    required=required,
                    default=None if required else default.default,
                    type=click_type,
                )
                params.append(option)
            elif isinstance(default, _Argument):
                arg_name = default.name or name
                required = default.default is ...
                argument = click.Argument(
                    [arg_name],
                    required=required,
                    default=None if required else default.default,
                    type=click_type,
                )
                params.append(argument)
            else:
                required = default is inspect.Signature.empty
                argument = click.Argument(
                    [name],
                    required=required,
                    default=None if required else default,
                    type=click_type,
                )
                params.append(argument)

        def callback(**kwargs):
            return func(**kwargs)

        return click.Command(func.__name__.replace("_", "-"), params=params, callback=callback)

    @staticmethod
    def _map_type(annotation: Any) -> click.types.ParamType:
        if annotation in (int, float, bool, str):
            return {
                int: click.INT,
                float: click.FLOAT,
                bool: click.BOOL,
                str: click.STRING,
            }[annotation]
        return click.STRING
