"""Benchmark model plugins.

A plugin is a module in this package exposing one function:

    def prepare(batch: int, cfg: dict) -> dict
        returns {
          'model':  BF16 eval model on CPU (worker moves it to the device),
          'inputs': CPU input, a Tensor or a dict[str, Tensor]
                    (worker moves to the device once, OUTSIDE the timer),
          'call':   fn(runner, inputs_on_device) -> raw output
                    (runner is the model or torch.compile(model, backend=ft.backend)),
          'meta':   JSON-serializable description of the inputs,
        }

and two output helpers used OUTSIDE the timer:

    def to_cpu(raw_output) -> torch.Tensor     # detached float CPU tensor
    def check(cpu_tensor, batch) -> dict       # raise on invalid; return metadata

Add a model by dropping a module here and running:
    python bench/runner.py --model <module_name> ...
"""
import importlib

KNOWN = ('bert', 'vit', 'resnet')


def load_plugin(name):
    return importlib.import_module(f'plugins.{name}')
