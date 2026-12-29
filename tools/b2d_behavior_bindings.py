"""Audit Bench2Drive 0.0.4 scenario bindings offline, using only Python AST and XML.

Run python -B tools/b2d_behavior_bindings.py. No simulation libraries are
imported. The CSV describes source dependencies, not tested scenario coverage.
Only explicit SUPPORTED membership indicates a bound original subtree.
PRESETS is independent and never used as a fallback.
"""
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / '.sources/Bench2Drive/scenario_runner/srunner'
LITE = ROOT / 'python/carla_lite'
DOC = ROOT / 'docs/b2d_semantics'
XML = ROOT / 'logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml'
OUT = DOC / 'behavior_bindings.csv'
ATOMS = 'scenariomanager/scenarioatomics/'
MODULES = {
    'atomic_behaviors': ATOMS + 'atomic_behaviors.py',
    'atomic_trigger_conditions': ATOMS + 'atomic_trigger_conditions.py',
    'atomic_criteria': ATOMS + 'atomic_criteria.py',
    'background_manager': 'tools/background_manager.py',
    'scenario_helper': 'tools/scenario_helper.py',
}


def parse(path):
    return ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))


def declared(path, symbol):
    """Reject dynamic or duplicate declarations, without importing a runtime."""
    choices = [n.value for n in parse(path).body
               if isinstance(n, ast.Assign) and len(n.targets) == 1
               and getattr(n.targets[0], 'id', None) == symbol]
    if len(choices) != 1:
        raise ValueError(f'Expected one explicit {symbol} in {path}')
    value = choices[0]
    if (isinstance(value, ast.Call) and getattr(value.func, 'id', None) in ('frozenset', 'set', 'tuple')
            and len(value.args) == 1 and not value.keywords):
        value = value.args[0]
    names = ast.literal_eval(value)
    if not isinstance(names, (tuple, list, set)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f'Expected literal string names for {symbol}')
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate name in {symbol}')
    return set(names)


def source_index():
    classes, imports, helpers, lines, readers = {}, {}, {}, {}, {}
    for path in sorted((SRC / 'scenarios').glob('*.py')):
        tree = parse(path)
        imports[path] = {a.asname or a.name: (m.module, a.name)
                         for m in tree.body if isinstance(m, ast.ImportFrom) for a in m.names}
        helpers[path] = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes[node.name] = path, node
                if node.name == 'BackgroundBehavior':
                    for call in ast.walk(node):
                        if (isinstance(call, ast.Call) and getattr(call.func, 'attr', None) == 'get'
                                and call.args and isinstance(call.args[0], ast.Constant)):
                            key = call.args[0].value
                            if isinstance(key, str) and key.startswith('BA_'):
                                readers[key] = call.lineno
    for mod, path in MODULES.items():
        # Last definition wins, as in Python (e.g. LeaveSpaceInFront).
        lines[mod] = {node.name: node for node in parse(SRC / path).body
                      if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    return classes, imports, helpers, lines, readers


def inheritance(classes, name):
    mro = []
    while name != 'BasicScenario':
        if name in mro:
            raise ValueError(f'Inheritance cycle: {name}')
        mro.append(name)
        _, node = classes[name]
        if len(node.bases) != 1 or not isinstance(node.bases[0], ast.Name):
            raise ValueError(f'Review changed class hierarchy: {name}')
        name = node.bases[0].id
    return mro


def trace(index, task):
    """Resolve scenario-owned overrides, self/super calls and local file helpers.

    Include setup and criteria separately from the behavior. Branches are a
    conservative union, e.g. standalone collision criteria may be disabled in
    route mode. Shared BasicScenario infrastructure is outside this scan.
    """
    classes, imports, helpers, lines, readers = index
    mro = inheritance(classes, task['name'])
    methods = {name: {fn.name: fn for fn in classes[name][1].body if isinstance(fn, ast.FunctionDef)}
               for name in mro}
    def resolve(method, offset=0):
        return next(((c, methods[c][method]) for c in mro[offset:] if method in methods[c]), None)

    owner, behavior = resolve('_create_behavior')
    path = classes[owner][0]
    if f'{path.name}#L{behavior.lineno}' != task['behavior']:
        raise ValueError(f'Behavior moved; review {task["name"]}')
    deps = defaultdict(set)
    visited = set()
    pending = [resolve(m) for m in ('__init__', '_initialize_actors', '_setup_scenario_trigger',
                                    '_create_test_criteria', '_create_behavior')]
    while pending:
        entry = pending.pop()
        if not entry or entry in visited:
            continue
        visited.add(entry)
        cls, fn = entry
        file = classes[cls][0]
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
            func = call.func
            if isinstance(func, ast.Name):
                if func.id in helpers[file]:
                    pending.append((cls, helpers[file][func.id]))
                module, name = imports[file].get(func.id, ('', ''))
                mod = (module or '').rsplit('.', 1)[-1]
                if mod in MODULES:
                    definition = lines[mod][name]
                    deps[mod].add(f'{name}:L{definition.lineno}')
                    if mod == 'background_manager':
                        keys = {n.value for n in ast.walk(definition) if isinstance(n, ast.Constant)
                                and isinstance(n.value, str) and n.value.startswith('BA_')}
                        if not keys:
                            raise ValueError(f'No background key for {name}')
                        for key in keys:
                            deps['background_activity'].add(f'{key}:L{readers[key]}')
            if isinstance(func, ast.Attribute):
                obj = func.value
                if isinstance(obj, ast.Name) and obj.id == 'self':
                    pending.append(resolve(func.attr))
                elif isinstance(obj, ast.Call) and getattr(obj.func, 'id', None) == 'super':
                    pending.append(resolve(func.attr, mro.index(cls) + 1))
                elif func.attr not in {'add_child', 'append', 'format', 'distance', 'cross'}:
                    if isinstance(obj, ast.Name) and obj.id == 'CarlaDataProvider':
                        deps['provider'].add(func.attr)
                    elif isinstance(obj, ast.Name) and obj.id == 'carla':
                        deps['carla'].add('carla.' + func.attr)
                    elif ast.unparse(func).startswith('py_trees.'):
                        deps['composites'].add(func.attr)
                    else:
                        deps['calls'].add(func.attr)
    out = {key: ' | '.join(sorted(deps[key])) for key in (*MODULES, 'background_activity', 'provider',
                                                           'carla', 'calls', 'composites')}
    out.update(mro=' > '.join(mro + ['BasicScenario']), behavior_owner=owner,
               behavior_file=path.relative_to(SRC).as_posix(), behavior_line=behavior.lineno,
               behavior_sha256_lf=hashlib.sha256(path.read_text(encoding='utf-8').encode()).hexdigest())
    return out


def main():
    data = json.loads((DOC / 'data.json').read_text(encoding='utf-8'))
    tasks = data['tasks']
    names = {t['name'] for t in tasks}
    routes, params = defaultdict(set), defaultdict(set)
    ids = set()
    for route in ET.parse(XML).getroot().findall('route'):
        event, = route.findall('scenarios/scenario')
        rid, name = route.attrib['id'], event.attrib['type']
        if rid in ids or event.find('trigger_point') is None:
            raise ValueError(f'Duplicate route or missing trigger: {rid}')
        ids.add(rid)
        routes[name].add(route.attrib['town'] + '/' + rid)
        params[name].update(child.tag for child in event)
    if len(names) != 44 or len(tasks) != 44 or len(ids) != 220 or names != set(routes):
        raise ValueError('Expected exactly the audited 44 scenarios and 220 routes')
    bound = declared(LITE / 'b2d_native.py', 'SUPPORTED')
    presets = declared(LITE / 'scenarios.py', 'PRESETS')
    if not (bound | presets) <= names:
        raise ValueError(f'Unreviewed declarations: {(bound | presets) - names}')
    index = source_index()
    rows = []
    for task in tasks:
        name = task['name']
        if routes[name] != {r['town'] + '/' + r['id'] for r in task['routes']} or len(routes[name]) != 5:
            raise ValueError(f'Route mismatch: {name}')
        info = trace(index, task)
        rows.append(dict(id=task['id'], scenario=name, task_zh=task['cn'],
                         native_bound=int(name in bound), approx_preset=int(name in presets),
                         native_dispatch='SUPPORTED' if name in bound else 'UNBOUND',
                         auto_fallback=0, route_count=len(routes[name]),
                         routes=' | '.join(sorted(routes[name])), xml_fields=' | '.join(sorted(params[name])),
                         behavior_file=info.pop('behavior_file'), behavior_line=info.pop('behavior_line'),
                         behavior_owner=info.pop('behavior_owner'), inheritance=info.pop('mro'),
                         behavior_url=task['behaviorUrl'], **info))
    with OUT.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} classes, {len(ids)} routes, {len(bound)} original subtree bindings, '
          f'{len(names-bound)} unbound, {len(presets)} explicit presets, no automatic fallback')


if __name__ == '__main__':
    main()
