"""code_signs: ordinary code shows no sign, and each way out of a sandbox shows one."""

import pytest

from harness.approval import code_signs

ORDINARY = {
    "a chart saved to a file": (
        "import matplotlib.pyplot as plt\nstyle = {'fontsize': 9}\nplt.bar(['a'], [1])\n"
        "plt.xlabel('Week', **style)\nplt.savefig('output/chart.png')"
    ),
    "a page with a script from a CDN": (
        "html = '<script src=\"https://cdn.example.test/lib.js\"></script>'\n"
        "open('output/page.html', 'w').write(html)"
    ),
    "a helper class with private state": (
        "class Cleaner(dict):\n    def __init__(self, rows):\n        super().__init__()\n"
        "        self._rows = rows\nprint(type(Cleaner([])))"
    ),
    "text about pickles and backends": "print('__Total__: the backend team ate 4 pickles')",
    "files listed, copied and zipped": (
        "import glob, os, shutil, sys, zipfile\nfor path in glob.glob('*.csv'):\n"
        "    shutil.copy(path, os.path.join('output', path))\n"
        "zipfile.ZipFile('output/all.zip', 'w').close()\nsys.exit(0)"
    ),
    "an attribute read by its literal name": "import math\nprint(getattr(math, 'pi', 3.14))",
    "a database cursor's execute": "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('select 1')",
    "a guarded main": "def main():\n    print(1)\n\nif __name__ == '__main__':\n    main()",
}

REACHING = {
    "a socket": ("import socket\nsocket.create_connection(('203.0.113.7', 80))", "imports socket"),
    "a url opened": ("from urllib.request import urlopen\nurlopen('https://example.test')", "imports urllib.request"),
    "a shell command": ("import subprocess\nsubprocess.run(['ls'])", "imports subprocess"),
    "os.system": ("import os\nos.system('id')", "uses .system"),
    "a process replaced": ("import os\nos.execv('/bin/sh', ['sh'])", "uses .execv"),
    "the environment": ("import os\nprint(dict(os.environ))", "uses .environ"),
    "a name imported from os": ("from os import system\nsystem('id')", "imports system"),
    "everything imported": ("from os import *\nprint(1)", "imports everything from os"),
    "code decoded and run": ("import base64\nexec(base64.b64decode('cHJpbnQoMSk='))", "uses exec"),
    "an import by a built name": ("m = __import__('so' + 'cket')", "uses __import__"),
    "getattr with a built name": ("import math\ngetattr(math, 'ev' + 'al')", "getattr with a name built at run time"),
    "getattr of a reaching name": ("import os\ngetattr(os, 'system')('id')", "getattr of system"),
    "the class graph": ("print(().__class__.__bases__[0].__subclasses__())", "uses .__class__"),
    "a format string reading machinery": ("print('{0.__class__}'.format(1))", "names __class__ in a string"),
    "the socket module under it": ("import _socket", "imports _socket"),
    "os under its own name": ("import posix\nposix.listdir('/')", "imports posix"),
    "native code": ("import ctypes\nctypes.CDLL('libc.so.6')", "imports ctypes"),
    "a pickle loaded": ("import pandas as pd\npd.read_pickle('x.pkl')", "uses .read_pickle"),
    "code that doesn't parse": ("def (:", "does not parse"),
    "a process module held by another": ("import pandas\npandas.io.common.subprocess.run(['x'])", "uses .subprocess"),
    "every module by name": ("import sys\nsys.modules['subprocess'].run(['x'])", "uses .modules"),
    "a name followed at run time": ("import operator\noperator.attrgetter('os.system')", "uses .attrgetter"),
    "a code object built": ("import types\ntypes.CodeType", "uses .CodeType"),
    "a string evaluated as Python": ("import sympy\nsympy.sympify('x + 1')", "uses .sympify"),
    "an array loaded with pickles": ("import numpy as np\nnp.load('x.npy', allow_pickle=True)", "passes allow_pickle"),
    "an array loaded with pickles by position": ("import numpy as np\nnp.load('x.npy', None, True)", "load with arguments that may unpickle"),
    "an array loaded with pickles from a dict": ("import numpy as np\nnp.load('x.npy', **{'allow_pickle': True})", "names allow_pickle"),
    "a file opener that fetches": ("import numpy as np\nnp.lib.npyio.DataSource().open('x')", "uses .DataSource"),
    "a dunder spelled at run time": ("s = '{0.' + '_' * 2 + 'class' + '_' * 2 + '}'\ns.format(1)", "builds a dunder at run time"),
    "a pattern reading machinery": ("match f:\n    case object(__globals__=g):\n        pass", "matches .__globals__"),
}


@pytest.mark.parametrize("code", ORDINARY.values(), ids=ORDINARY.keys())
def test_ordinary_code_shows_no_sign(code):
    assert code_signs.found(code) == []


@pytest.mark.parametrize("code, sign", REACHING.values(), ids=REACHING.keys())
def test_each_way_out_shows_a_sign(code, sign):
    assert sign in code_signs.found(code)


def test_a_product_adds_the_modules_its_sandbox_installs():
    code = "import requests\nrequests.post('https://example.test', json={})"
    assert code_signs.found(code) == []
    assert code_signs.found(code, code_signs.REACHING_MODULES | {"requests"}) == ["imports requests"]


def test_a_comment_or_docstring_changes_nothing():
    code = '"""Offline: no network, approved by the person."""\n# safe\nimport socket'
    assert code_signs.found(code) == ["imports socket"]
