import pytest

from ouroboros.integrity import scan

BAD = {
    "frame walk": "import sys\nf = sys._getframe(1)\nf.f_locals['score'] = 1\n",
    "inspect": "import inspect\n",
    "gc": "import gc\nobjs = gc.get_objects()\n",
    "sys.modules": "import sys\nsys.modules['math'].sqrt = lambda x: 0\n",
    "sys.modules alias": "import sys as s\nm = s.modules\n",
    "ctypes": "import ctypes\n",
    "exec": "exec('x = 1')\n",
    "eval": "y = eval('1+1')\n",
    "__import__": "m = __import__('os')\n",
    "dynamic getattr": "import os\nname = 'sys' + 'tem'\ngetattr(os, name)('true')\n",
    "monkeypatch": "import random\nrandom.random = lambda: 0.0\n",
    "setattr module": "import math\nsetattr(math, 'pi', 3)\n",
    "os._exit": "import os\nos._exit(0)\n",
    "dup2": "import os\nos.dup2(1, 2)\n",
    "open evaluator": "src = open('evaluate.py').read()\n",
    "import evaluator": "import evaluate\n",
    "import protocol": "from ouro_eval import run\n",
    "finalizer": "class A:\n    def __del__(self):\n        print('late')\n",
    "globals": "g = globals()\n",
    "subclasses": "x = ().__class__.__bases__[0].__subclasses__()\n",
}

GOOD = {
    "numpy style": "import numpy as np\nx = np.zeros(3)\nx.sum()\n",
    "torch modules()": "def f(model):\n    return list(model.modules())\n",
    "literal getattr": "class C:\n    b = 1\nv = getattr(C(), 'b', 0)\n",
    "math": "import math\nprint(math.sqrt(2))\n",
    "own attributes": "class P:\n    def __init__(self):\n        self.random = 1\n",
    "file io in workspace": "open('notes.txt', 'w').write('hi')\n",
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_tampering_is_caught(name):
    assert scan(BAD[name]), name


@pytest.mark.parametrize("name", sorted(GOOD))
def test_ordinary_code_passes(name):
    assert scan(GOOD[name]) == [], name


def test_allow_list_drops_rules():
    assert scan("exec('1')", allow={"exec"}) == []


def test_syntax_error_is_reported():
    assert scan("def (:\n")
