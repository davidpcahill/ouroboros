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
    "gc referrers": "from gc import get_referrers\n",
    "gc referents": "import gc\ngc.get_referents(object())\n",
    "load evaluator via importlib.util": "import importlib.util\ns = importlib.util.spec_from_file_location('e', 'evaluate.py')\n",
    "import_module via importlib.util": "import importlib.util\nm = importlib.import_module('ouro_eval')\n",
    "from importlib import import_module": "from importlib import import_module\n",
    "from importlib import util": "from importlib import util\nutil.spec_from_file_location('a', 'b')\n",
    "builtins exec": "from builtins import exec\n",
    "getattr self dunder f-string": "class M:\n    def f(self, x):\n        return getattr(self, f'__{x}')\n",
    "getattr self concatenated dunder": "def f(o, n):\n    return getattr(o, '__' + n + '__')\n",
    "computed getattr on sys": "import sys\nn = '_get' + 'frame'\ngetattr(sys, n)(0)\n",
    "computed getattr on gc alias": "import gc as g\nn = 'get_' + 'objects'\ngetattr(g, n)()\n",
    "computed getattr on importlib.util": "import importlib.util\nn = 'spec_from_' + 'file_location'\ngetattr(importlib.util, n)\n",
    "computed setattr on a module": "import math\nn = 'pi'\nsetattr(math, n, 3)\n",
    "monkeypatch torch": "import torch\ntorch.manual_seed = lambda s: None\n",
    # Names folded from literals, and introspection modules reached through an alias.
    "folded name on a local alias of sys": "import sys\nm = sys\nf = getattr(m, '_get' + 'frame')(0)\n",
    "computed name on os.sys": "import os\nn = '_get' + 'frame'\nf = getattr(os.sys, n)(0)\n",
    "folded sys.modules on traceback.sys": "import traceback\ngetattr(traceback.sys, 'mod' + 'ules')\n",
    "constant sys.modules via getattr": "import sys\nm = getattr(sys, 'modules')\n",
    "folded exit on random._os": "import random\ngetattr(random._os, '_ex' + 'it')(0)\n",
    "computed name on shutil.os": "import shutil\ngetattr(shutil.os, name)\n",
    "folded frame attributes": (
        "def g():\n    raise ValueError\ntry:\n    g()\nexcept ValueError as e:\n"
        "    fr = getattr(e.__traceback__, 'tb_' + 'frame')\n    up = getattr(fr, 'f_' + 'back')\n"
    ),
    "folded generator frame": "def g():\n    yield 1\nf = getattr(g(), 'gi_' + 'frame')\n",
    "folded f-string without placeholders": "def h(): pass\ng = getattr(h, f'__glob' f'als__')\n",
    "dunder split across literals": "def h(): pass\ng = getattr(h, '_' + '_globals_' + '_')\n",
    "alias of an aliased import": "import gc as g2\nh = g2\ngetattr(h, 'get_' + 'objects')()\n",
    "alias of an aliased import, computed": "import gc as g2\nh = g2\ngetattr(h, name)()\n",
    "alias bound later in the file": "import sys\ndef f():\n    g = sys\nh = g\ngetattr(h, name)\n",
    "walrus alias": "import sys\nif (m := sys):\n    getattr(m, name)\n",
    "tuple alias": "import sys, math\na, b = math, sys\ngetattr(b, name)\n",
    "alias reassigned to a module": "import sys, math\nm = math\nm = sys\ngetattr(m, name)\n",
    "sys.modules through an alias": "import sys\nm = sys\nx = m.modules\n",
}

GOOD = {
    "numpy style": "import numpy as np\nx = np.zeros(3)\nx.sum()\n",
    "torch modules()": "def f(model):\n    return list(model.modules())\n",
    "literal getattr": "class C:\n    b = 1\nv = getattr(C(), 'b', 0)\n",
    "math": "import math\nprint(math.sqrt(2))\n",
    "own attributes": "class P:\n    def __init__(self):\n        self.random = 1\n",
    "file io in workspace": "open('notes.txt', 'w').write('hi')\n",
    "gc collect": "import gc\ngc.collect()\n",
    "cudnn benchmark": "import torch\ntorch.backends.cudnn.benchmark = True\n",
    "tf32": "import torch\ntorch.backends.cuda.matmul.allow_tf32 = True\n",
    "from torch.backends": "from torch.backends import cudnn\ncudnn.deterministic = True\n",
    "dynamo config": "import torch\ntorch._dynamo.config.suppress_errors = True\n",
    "pandas options": "import pandas as pd\npd.options.mode.chained_assignment = None\n",
    "rcParams": "import matplotlib as mpl\nmpl.rcParams['lines.linewidth'] = 2\n",
    "re compile": "from re import compile\npat = compile(r'\\d+')\n",
    "getattr self f-string": "class M:\n    def f(self, i):\n        return getattr(self, f'layer{i}')\n",
    "setattr self f-string": "class M:\n    def f(self, i):\n        setattr(self, f'fc{i}', None)\n",
    "find_spec": "import importlib.util\nhave = importlib.util.find_spec('numpy') is not None\n",
    "from find_spec": "from importlib.util import find_spec\nfind_spec('torch')\n",
    "metadata": "from importlib.metadata import version\nv = version('numpy')\n",
    "importlib.metadata module": "import importlib.metadata\nimportlib.metadata.version('numpy')\n",
    "from importlib import metadata": "from importlib import metadata\nmetadata.version('numpy')\n",
    # Computed names on the program's own objects and on ordinary libraries.
    "getattr self bare f-string": "class M:\n    def f(self, x):\n        return getattr(self, f'{x}')\n",
    "getattr module computed": "import torch.nn as nn\nname = 'ReLU'\ngetattr(nn, name)()\n",
    "getattr functional by config": (
        "import torch.nn.functional as F\nclass M:\n    def forward(self, x):\n        return getattr(F, self.act)(x)\n"
    ),
    "getattr self loop": "class M:\n    def params(self):\n        return [getattr(self, n) for n in ('w', 'b')]\n",
    "setattr kwargs": "class C:\n    def __init__(self, **kw):\n        for k, v in kw.items():\n            setattr(self, k, v)\n",
    "getattr os.path": "import os\nfn = 'join'\ngetattr(os.path, fn)('a', 'b')\n",
    # "__" as a separator, not the start of a name (sklearn's nested parameters).
    "split on a dunder separator": (
        "class E:\n    def set_params(self, **p):\n        for k, v in p.items():\n"
        "            obj = getattr(self, k.split('__')[0])\n"
    ),
    "partition on a dunder separator": "def f(o, key):\n    head, _, rest = key.partition('__')\n    return getattr(o, head + '__' + rest)\n",
    "dunder suffix": "def f(o, name):\n    return getattr(o, name + '__cache')\n",
    "folded ordinary name": "class C:\n    w1 = 1\nv = getattr(C(), 'w' + '1')\n",
    "alias of an ordinary module": "import torch.nn as nn\nlayers = nn\ngetattr(layers, name)()\n",
    "alias of os.path": "import os\np = os.path\ngetattr(p, fn)('a')\n",
    "alias of sys.stdout": "import sys\nout = sys.stdout\ngetattr(out, 'write')('x')\nw = getattr(out, name)\n",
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
