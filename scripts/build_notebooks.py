"""Generate consistent notebooks from the auditable exercise catalog."""
import ast
import copy
import json
import re
from hashlib import sha256
from pathlib import Path
import nbformat as nbf
from usaaio_check.catalog import EXERCISES
from scripts.lesson_copy import DOCSTRINGS, INTRO, PREDICTIONS, RULES, TAKEAWAYS, load_exercise_copy
ROOT = Path(__file__).resolve().parents[1]
REPO = 'dujing82-blip/usaaio_numpy_course'
NAMES = {
 '0':'00_setup_and_how_to_use', '1':'01_arrays_and_shapes',
 '2':'02_elementwise_and_broadcasting','3':'03_dot_matmul_transpose',
 '4':'04_linear_algebra_toolbox','5':'05_where_it_shows_up_in_ai',
 'A':'06_mock_exam_A','B':'06_mock_exam_B','7':'07_pytorch_bridge'}
TOPICS = {
 '1':['A1','A2','A2','A4','A3','A3','A3','A4','A4 A5','A4 A5','A5 E6','A6','A6','A6','A2 A6'],
 '2':['B1','B1 B4','B2','B3','B4','B4','B4','B5','B6','B6','B2 B6','B2 E1'],
 '3':['C1','C1 B5','C2','C2','C2','C3','C3 C4','C4 E2','C4 B3','C5','C6','C6','C6'],
 '4':['D1','D1','D2','D3','D3','D3','D4','D4','D5','D5 E4','D2','E5'],
 '5':['E1','E1','E1 C3','E2','E3','E4','E4','E5','D4 D5 E5','E6','B6 E1','B1 E4','E4 B5'],
 '7':['A4 A5 A6 B5 C4 E7','B1 E1 E7','E1 E2 E7','E7','C5 E4 E7','E7']}
ALIAS = {'A.1':'1.9','A.2':'2.4','A.3':'4.2','A.4':'3.8','A.6':'3.12','B.1':'4.5','B.2':'5.1','B.3':'7.3','B.4':'5.5','B.5':'7.5'}
COPY = load_exercise_copy()
if COPY.keys() != EXERCISES.keys():
    raise ValueError('The lesson text and exercise catalog have different IDs.')
POINTS = {'A':[10,10,10,15,45,10],'B':[20,15,15,30,20]}
TITLES = {
    '0': 'Start Here: Set Up Colab', '1': 'Arrays and Shapes',
    '2': 'Elementwise Operations and Broadcasting', '3': 'Dot Products, Matrix Multiplication, and Transpose',
    '4': 'Linear Algebra Toolbox', '5': 'How AI Models Use Array Operations',
    'A': 'Mock Exam A: NumPy', 'B': 'Mock Exam B: NumPy and PyTorch', '7': 'From NumPy to PyTorch',
}
SOURCE_OVERRIDES = {'A.5': '2026 R1 P5.3–5.15', 'B.3': '2025 R1 P2.10–2.11', 'B.5': '2025 R2 P2.5 and P2.7', '7.1': 'Course knowledge map'}

spec = (ROOT/'BUILD_SPEC.md').read_text(encoding='utf-8')
metadata = {}
for line in spec.splitlines():
    m = re.match(r'\| (\d+\.\d+)(?: (★+))? \| (.*?) \|(?: |$)', line)
    if m:
        exercise_id, stars, title = m.groups()
        source = re.search(r'\((202[456][^)]*)\)', title)
        metadata[exercise_id] = (stars or '★★★', source[1] if source else 'Course knowledge map')

class Stubber(ast.NodeTransformer):
    def visit_FunctionDef(self,node):
        doc = node.body[0] if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str) else None
        node.body = ([doc] if doc else [])+[ast.Expr(ast.Constant('YOUR CODE HERE')),ast.Return(ast.Constant(None if node.name=='__init__' else Ellipsis))]
        return node

def decorate_code(code, docs):
    lines = code.splitlines()
    functions = sorted((n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)),
                       key=lambda n: n.lineno)
    # Insert one docstring per function without reformatting the reference code
    # or removing existing comments (including the attention shape comments).
    for node, doc in reversed(list(zip(functions, docs, strict=True))):
        lines.insert(node.lineno, ' ' * (node.col_offset + 4) + repr(doc))
    return '\n'.join(lines) + '\n'


def rule_copy(rules):
    grouped = []
    for target, checks in rules.items():
        items = []
        for key, value in checks.items():
            if key == 'max_loops':
                items.append(f'use at most {value} explicit loop over steps and no comprehensions')
            elif value:
                items.append(RULES[key])
        if items:
            instructions = ', '.join(items[:-1]) + ', and ' + items[-1] if len(items) > 1 else items[0]
            grouped.append(f'- In `{target}`, {instructions}.')
    return 'Use only the imports from Setup.' + ('\n\n' + '\n'.join(grouped) if grouped else ' Loops are allowed in this exercise.')


def badge(name,folder='notebooks'):
    url=f'https://colab.research.google.com/github/{REPO}/blob/main/{folder}/{name}.ipynb'
    return f'[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})'

def setup(section):
    s = '''# @title Setup (run first)
!pip -q install git+https://github.com/dujing82-blip/usaaio_numpy_course.git
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from usaaio_check import grade, check_rules, show_shape, NO_LOOPS, PURE
from usaaio_check.exercise_tests import evaluate, regression_args, mlp_args
from usaaio_check.datasets import random_embeddings, blobs, titanic_like, iaio_kmeans_table
np.set_printoptions(precision=4, suppress=True)
exercise_results = {}
'''
    if section in ('7','B'):
        s += '''import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
torch.set_num_threads(1)
torch.manual_seed(2026)
'''
    if section=='B':
        s += 'from sklearn.preprocessing import StandardScaler\n'
    return s

def make(section):
    name=NAMES[section]
    nb=nbf.v4.new_notebook()
    nb.metadata.update(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11'),colab=dict(name=name+'.ipynb'))
    cells=[]
    opening = ('Use a CPU runtime. Run **Setup** before you start the timer. Write your shape predictions before coding, and add your answers only where you see `YOUR CODE HERE`.' if section in POINTS else
               'This notebook runs on a CPU and uses small, generated examples. Run **Setup** first, then read the tasks in order. Write down your shape predictions before coding. Add your answers only where you see `YOUR CODE HERE`, then run your code and the grader. An empty answer will show `FAIL`. Try again until the grader shows `ALL PASS`.')
    if section == '0':
        opening = 'New to NumPy or Colab? Start here. You’ll run a cell, check an array’s shape, and learn how to use the exercises in the rest of the course.'
    cells.append(nbf.v4.new_markdown_cell(f'# {TITLES[section]}\n\n{badge(name)}\n\n{opening}'))
    cells.append(nbf.v4.new_code_cell(setup(section),metadata={'tags':['setup']}))
    if section=='0':
        cells.append(nbf.v4.new_markdown_cell('''## Your first five minutes

1. Open this notebook in Colab and choose **File → Save a copy in Drive** to keep your work.
2. Use a CPU runtime. Run the **Setup** cell once by clicking the play button next to it. Setup installs the course’s grading tools and needs internet access. The exercises generate their own data.
3. Run the example below. It starts with two rows of three numbers. The shape is `(2, 3)`, `ndim` is `2` because there are two axes, and `size` is `6` because there are six entries.
4. In the practice notebooks, read the task and predict the shapes before you write code. Replace the placeholder in the answer cell, then run that cell and its grader. Open a hint if you get stuck.

Python counts from zero, so `X[0]` is the first row. A shape like `(3,)` has one axis. A column with three rows has two axes and shape `(3, 1)`.

The grader is for practice. It flags common rule violations and checks the code, but you still need to review your written answers, shape predictions, and plots.'''))
        cells.append(nbf.v4.new_code_cell('X = np.array([[1,2,3],[4,5,6]])\nshow_shape(X=X, row=X[0], column=X[:,0], column_with_axis=X[:,:1])\nprint(X)'))
        cells.append(nbf.v4.new_markdown_cell('''## Four-week plan
| Week | Work |
|---|---|
| 1 | Arrays and shapes, then elementwise operations and broadcasting |
| 2 | Dot products, matrix multiplication, and transpose, then linear algebra |
| 3 | Array operations in AI, followed by optional PyTorch practice |
| 4 | Two 60-minute mock exams |

One star (`★`) means one main operation. Two stars (`★★`) mean you’ll need to think about shapes. Three stars (`★★★`) mean several steps. Try three to five tasks per session.'''))
        cells.append(nbf.v4.new_markdown_cell('## Ready to move on?\n\n- [ ] I can run a cell and save my notebook.\n- [ ] I can tell a flat array from a two-dimensional column.\n- [ ] I know how to use a grader result to decide what to try next.\n\nNext, open [Arrays and Shapes](01_arrays_and_shapes.ipynb).'))
    else:
        if section in POINTS:
            cells.append(nbf.v4.new_markdown_cell('## Timed practice — 60 minutes, 100 points\n\nThis is a practice exam adapted from past problems. It is not an official paper. Read the [mock exam rules](https://github.com/dujing82-blip/usaaio_numpy_course/blob/main/notebooks/MOCK_RULES.md) before starting. Keep the hints and instructor answers closed while the timer is running. The code score gives points for a problem only when all its parts pass. Review your written answers and plots separately.\n\n'+('Use NumPy. The word vectors are generated for practice.' if section=='A' else 'Use the provided NumPy, pandas, scikit-learn, and PyTorch imports. The data is generated for practice.')))
        else:
            cells.append(nbf.v4.new_markdown_cell('## Before you start\n\n'+INTRO[section]))
        if section=='7':
            cells.append(nbf.v4.new_markdown_cell('## Try a few tensor operations\n\n`view` changes a tensor’s shape without copying it when the data layout allows it. `reshape` can make a copy when needed. `meshgrid` makes a grid from coordinate vectors. In the example below, it pairs each of three positions on one axis with each of three on the other.'))
            cells.append(nbf.v4.new_code_cell("a = np.array([1.,2.,3.],dtype=np.float32)\nt = torch.from_numpy(a).float().to('cpu')\nshow_shape(t=t, column=t.view(-1,1))\nu = torch.linspace(0,1,3)\ng0,g1 = torch.meshgrid(u,u,indexing='ij')\nshow_shape(grid0=g0, grid1=g1)\nprint(t.detach().numpy())"))
        ids=[id for id in EXERCISES if id.startswith(section+'.')]
        for index,id in enumerate(ids):
            entry=EXERCISES[id]
            base=ALIAS.get(id,id)
            title, task, shapes, hint, check, *why = COPY[id]
            stars, source = metadata.get(base, ('★★★', 'Course knowledge map'))
            source = SOURCE_OVERRIDES.get(id, source)
            topics = TOPICS.get(base.split('.')[0], [])
            topic = topics[int(base.split('.')[1])-1] if topics else 'E5 D4 D5'
            tags = ' '.join(f'[{x}]' for x in topic.split())
            rule_text = rule_copy(entry['rules'])
            pts = f' — {POINTS[section][index]} points' if section in POINTS else ''
            if id == 'A.6':
                task += ' In your written answer, write out the 3-by-4 matrix and show how you can build it from outer products.'
            if id == 'B.4':
                task += ' Fit the model on the training split and check its accuracy on the test split.'
            prediction = PREDICTIONS.get(id, 'Write down the shape of each input and output before you code. Use “scalar” for a single number.')
            text = (f'### Exercise {id} — {title} {stars}{pts}\n\n{tags}\n\n*Practice source — {source}.*'
                    f'\n\n{task}\n\n**Input and output shapes.** {shapes}\n\n**Rules.** {rule_text}'
                    f'\n\n**Before you code.** {prediction}')
            cells.append(nbf.v4.new_markdown_cell(text, metadata={'exercise_id':id}))
            response = '**My notes**\n\n_Write your shape predictions and any requested written work here._'
            cells.append(nbf.v4.new_markdown_cell(response, metadata={'tags':['prediction'], 'exercise_id':id}))
            code = decorate_code(entry['code'], DOCSTRINGS[id] if id in DOCSTRINGS else DOCSTRINGS[base])
            cells.append(nbf.v4.new_code_cell(code, metadata={'tags':['solution'], 'exercise_id':id}))
            cells.append(nbf.v4.new_code_cell(f'# @title Check exercise {id} (run without editing)\nexercise_results[{id!r}] = evaluate(globals(), {id!r})', metadata={'tags':['grader'], 'exercise_id':id}))
            purpose = f'**Why this is useful.** {why[0]}\n\n' if why else ''
            cells.append(nbf.v4.new_markdown_cell(purpose + f'<details><summary>Hint 1 — Getting started</summary>\n\n{hint}\n\n</details>\n\n<details><summary>Hint 2 — Checking your work</summary>\n\n{check}\n\n</details>'))
            if entry['plot']:
                cells.append(nbf.v4.new_code_cell(f'# @title View the plot after your code passes\nif exercise_results.get({id!r}, False):\n'+''.join('    '+l+'\n' for l in entry['plot'].splitlines()),metadata={'tags':['plot'],'exercise_id':id}))
            if id=='4.10':
                cells.append(nbf.v4.new_code_cell("if exercise_results.get('4.10',False):\n    W = np.random.default_rng(2026).normal(size=(4,24))\n    down,up = GQA_2_MLA(W)\n    show_shape(W_DKV=down,W_UM=up)\n    print(f'MSE: {np.mean((up@down-np.tile(W,(6,1)))**2):.4f}')"))
            if id=='5.1':
                cells.append(nbf.v4.new_code_cell("if exercise_results.get('5.1',False):\n    model = My_Linear_NumPy(3,2)\n    show_shape(vector=model.forward(np.zeros(3)),batch=model.forward(np.zeros((10,3))),sequence=model.forward(np.zeros((10,20,3))),extra=model.forward(np.zeros((10,20,30,3))))"))
        if section in POINTS:
            cells.append(nbf.v4.new_code_cell(f'points = {dict(zip(ids,POINTS[section]))!r}\nscore = sum(points[k] for k in points if exercise_results.get(k,False))\nprint(f"Code score: {{score}}/100 (a problem earns points only when all its parts pass)")'))
        next_section = {'1':'2','2':'3','3':'4','4':'5','5':'7','7':'A','A':'B'}.get(section, '0')
        takeaways = '\n'.join('- [ ] ' + item for item in TAKEAWAYS[section])
        next_link = f'[{TITLES[next_section]}]({NAMES[next_section]}.ipynb)'
        cells.append(nbf.v4.new_markdown_cell('## What you can do now\n\n' + takeaways +
                     '\n- [ ] Check the grader results, then revisit any shapes or written answers you got wrong.' +
                     f'\n\nNext, open {next_link}.'))
    # Keep existing IDs when the cell layout is unchanged so notebook links stay valid.
    path = ROOT/'notebooks'/f'{name}.ipynb'
    previous = nbf.read(path, as_version=4).cells if path.exists() else []
    for index, cell in enumerate(cells):
        if len(previous) == len(cells) and previous[index].cell_type == cell.cell_type:
            cell.id = previous[index].id
        else:
            cell.id = sha256(f'{name}:{index}'.encode()).hexdigest()[:8]
    nb.cells=cells
    nbf.write(nb,ROOT/'solutions'/f'{name}.ipynb')
    student=copy.deepcopy(nb)
    for cell in student.cells:
        if 'solution' in cell.metadata.get('tags',[]):
            tree=Stubber().visit(ast.parse(cell.source))
            cell.source=ast.unparse(ast.fix_missing_locations(tree)).replace("'YOUR CODE HERE'",'### YOUR CODE HERE ###')+'\n'
    nbf.write(student,ROOT/'notebooks'/f'{name}.ipynb')

if __name__=='__main__':
    for section in NAMES:
        make(section)
    (ROOT/'exercise_manifest.json').write_text(json.dumps({id:dict(title=COPY[id][0],targets=[t[0] for t in e['tests']],cases=sum(len(t[1]) for t in e['tests']),rules=e['rules']) for id,e in EXERCISES.items()},indent=2)+'\n')
    print(f'Generated {len(NAMES)} student + {len(NAMES)} solution notebooks, {len(EXERCISES)} exercises.')
