"""AI-facing offline task search: python -m salmonpy.manual バンド"""
import json
import re
from importlib.resources import files
from functools import lru_cache


def _validate_catalog(data, registry):
    """Check catalog references; these checks do not assess physical results."""
    if not isinstance(data, dict) or data.get('schema_version') != 'salmonpy.manual/3':
        raise ValueError('unsupported manual schema')
    if not isinstance(registry, dict) or registry.get('schema') != 'salmonpy.contract-registry/1':
        raise ValueError('unsupported contract registry')
    records = registry.get('contracts', {})
    documents = data.get('documents', {})

    def advisory(record):
        if not isinstance(record, dict) or not record.get('guides'):
            raise ValueError('advisory guide references required')
        if any(name not in documents for name in record['guides'].values()):
            raise ValueError('unknown advisory guide')
        if not isinstance(record.get('notes'), list) or any(not isinstance(note, str) for note in record['notes']):
            raise ValueError('advisory notes must be text')
        reference = record.get('unit_reference')
        if reference is not None and reference not in records:
            raise ValueError('unknown advisory unit reference')

    advisory(data.get('global_advisory'))
    for task in data['tasks']:
        if 'constraints' in task or 'units' in task.get('environment', {}):
            raise ValueError('unlabelled constraints/units must be replaced by contracts/advisory')
        advisory(task.get('advisory'))
        identifiers = task.get('contracts')
        bindings = task.get('contract_bindings')
        if not isinstance(identifiers, list) or any(not isinstance(item, str) for item in identifiers):
            raise ValueError('contracts must list schema identifiers')
        if len(identifiers) != len(set(identifiers)) or not isinstance(bindings, dict) or set(bindings) != set(identifiers):
            raise ValueError('contract bindings must match identifiers exactly')
        for identifier in identifiers:
            record = records.get(identifier, {})
            evidence = record.get('evidence', [])
            if record.get('enforcement') != 'enforced' or not evidence:
                raise ValueError('unknown or unverified contract: ' + identifier)
            verified = {item['check'] for item in evidence if item.get('scope') and item.get('test')}
            uses = bindings[identifier]
            if not isinstance(uses, list) or not uses:
                raise ValueError('contract requires a named API binding')
            for use in uses:
                if use.get('api') not in task['api'] or not use.get('scope'):
                    raise ValueError('contract must name a task API and limited scope')
                checks = use.get('checks')
                if not isinstance(checks, list) or not checks or any(check not in verified for check in checks):
                    raise ValueError('contract binding lacks reviewed checks')


def _read_json(resource):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(resource.read_text(encoding='utf-8'), object_pairs_hook=unique)


def _document(package, name):
    if (not isinstance(name, str) or not name or name.startswith('/')
            or "\\" in name or ':' in name
            or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('invalid package document path: ' + str(name))
    resource = package.joinpath(*name.split('/'))
    if not resource.is_file():
        raise ValueError('missing packaged guide: ' + name)
    return resource


def _load_catalog(package):
    catalog = package.joinpath('manual_catalog')
    data = _read_json(catalog.joinpath('catalog.json'))
    extra = data.pop('documents')
    if not isinstance(extra, list) or any(not isinstance(name, str) for name in extra):
        raise ValueError('additional document names must be a list of strings')
    if len(set(extra)) != len(extra):
        raise ValueError('duplicate additional document name')
    tasks = []
    ids, orders = set(), set()
    for resource in catalog.joinpath('tasks').iterdir():
        if not resource.is_file() or not resource.name.endswith('.json'):
            raise ValueError('unexpected task catalog asset: ' + resource.name)
        task = _read_json(resource)
        name, order = task.get('id'), task.pop('order', None)
        if (not isinstance(name, str) or re.fullmatch(r'[a-z][a-z0-9_]*', name) is None
                or resource.name != name + '.json' or name in ids):
            raise ValueError('duplicate or mismatched task id: ' + str(name))
        if type(order) is not int or order < 0 or order in orders:
            raise ValueError('missing, duplicate or invalid task order')
        ids.add(name)
        orders.add(order)
        tasks.append((order, task))
    if not tasks:
        raise ValueError('empty task catalog')
    data['tasks'] = [task for _, task in sorted(tasks, key=lambda item: item[0])]
    names = set(extra)
    for task in data['tasks']:
        names.update((task.get('guides') or {'guide': task['guide']}).values())
    data['documents'] = {
        name: {'sections': [{'heading': name, 'text': _document(package, name).read_text(encoding='utf-8')}]}
        for name in sorted(names)
    }
    for task in data['tasks']:
        guides = task.get('guides') or {'guide': task['guide']}
        task['instructions'] = [{'heading': lang, 'document': name} for lang, name in guides.items()]
        for lang, title in task.get('guide_section', {}).items():
            if title not in {section['title'] for section in _guide_sections(data['documents'][guides[lang]]['sections'][0]['text'])}:
                raise ValueError('missing guide section: ' + task['id'] + '/' + lang + '/' + title)
        if task['id'] in ('public_api', 'snapshots'):
            task['examples'] = list(dict.fromkeys(
                code for name in guides.values()
                for code in re.findall(r'```python\n(.*?)```', data['documents'][name]['sections'][0]['text'], re.S)
            ))
    _validate_catalog(data, _read_json(package.joinpath('contracts.json')))
    return data


@lru_cache(maxsize=1)
def _catalog_text():
    # Cache only immutable serialized text. Public callers always get fresh trees.
    return json.dumps(_load_catalog(files('salmonpy')), ensure_ascii=False)


def load():
    """Return an independent catalog; packaged resources are read once per process."""
    return json.loads(_catalog_text())


# Per-task and catalog-wide fields left out of compact search results. task_details
# returns the per-task fields and global_advisory for the selected task.
_COMPACT_TASK_OMITTED = ('advisory', 'contract_bindings', 'environment')
_COMPACT_OMITTED = ('getting_started', 'task_catalog', 'global_advisory', 'sources', 'environment')


def search(query, *, lang='ja', limit=5, compact=False):
    """Return bounded task summaries; retrieve one guide with task_details.

    compact=True leaves out per-task advisory/contract_bindings/environment and the
    catalog-wide blocks repeated on every search; it keeps beginner_intake and lists
    what was omitted. The selected task's task_details still returns them.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError('query must be nonempty text')
    if lang not in ('en', 'ja'): raise ValueError('lang must be en or ja')
    if type(limit) is not int or limit < 1:
        raise ValueError('limit must be a positive integer')
    if type(compact) is not bool:
        raise ValueError('compact must be boolean')
    data = load()
    stopwords = {'i', 'a', 'an', 'the', 'to', 'do', 'can', 'how', 'what', 'want',
                 'run', 'use', 'please', 'with', 'of', 'in', 'is', 'my'}
    tokens = [t for t in re.findall(r'[a-z0-9_]+|[^\x00-\x7f]+', query.casefold())
              if t not in stopwords]
    def matches(token, phrase):
        token=token.casefold()
        if token.isascii():
            return re.search(r'(?<![a-z0-9_])'+re.escape(token)+r'(?![a-z0-9_])', phrase.casefold()) is not None
        return token in phrase.casefold() or phrase.casefold() in token
    ranked = []
    for task in data['tasks']:
        phrases = [task['id'], task['intent'], *task.get('intent_i18n',{}).values(),
                   *task['keywords'], *task['api']]
        score = sum(1 for token in tokens for phrase in phrases if matches(token, phrase))
        if task['id'].casefold() in tokens: score += 100
        exact_keyword = any(query.casefold() == keyword.casefold() for keyword in task['keywords'])
        components=task.get('workflow_components',())
        hits=[component for component in components if matches(component,query)]
        required=task.get('workflow_required',())
        # A bare list such as "TDDFT FDTD" is also a combined-workflow query.
        # Additional words (e.g. "compare") must not imply coupling by default.
        remaining=query.casefold()
        for component in hits:
            remaining=re.sub(r'(?<![a-z0-9_])'+re.escape(component.casefold())+
                             r'(?![a-z0-9_])','',remaining)
        models_only=not re.sub(r'\band\b|と|[\s,+/&]+','',remaining)
        if (len(hits)>=2 and any(component in hits for component in required)
                and (models_only or any(word.casefold() in query.casefold()
                                           for word in task.get('workflow_keywords',())))):
            score += 100 * len(hits)
        if score:
            localized = {k:task[k] for k in ('id','api','inputs','outputs','contracts','contract_bindings','advisory','environment',
                                             'guide','guides','sample_files') if k in task}
            localized['intent'] = task.get('intent_i18n',{}).get(lang,task['intent'])
            ranked.append((score, exact_keyword, localized))
    tasks=[t for _, _, t in sorted(ranked,key=lambda x:(-x[0], -x[1]))[:limit]]
    if compact:
        return {'schema_version':data['schema_version'], 'query':query,
                'tasks':[{k:v for k,v in t.items() if k not in _COMPACT_TASK_OMITTED} for t in tasks],
                'matches':len(ranked),
                'details_command':'python -m salmonpy.manual --lang '+lang+' --task TASK_ID',
                'language':lang,
                'beginner_intake':data.get('beginner_intake_i18n',{}).get(lang,data['beginner_intake']),
                'omitted':{'task_fields':list(_COMPACT_TASK_OMITTED), 'catalog_fields':list(_COMPACT_OMITTED),
                           'note':'Read the selected task with details_command before calculating; '
                                  'it returns these task fields and global_advisory.',
                           'all_fields_command':'python -m salmonpy.manual --lang '+lang+' --all-fields QUERY'}}
    return {'schema_version':data['schema_version'], 'query':query,
            'tasks':tasks,
            'matches':len(ranked),
            'details_command':'python -m salmonpy.manual --lang '+lang+' --task TASK_ID',
            'language':lang,
            'getting_started':data.get('getting_started_i18n',{}).get(lang,data['getting_started']),
            'task_catalog':[{'id':t['id'], 'intent':t.get('intent_i18n',{}).get(lang,t['intent'])} for t in data['tasks']],
            'global_advisory':data['global_advisory'], 'sources':data['sources'],
            'environment':data['environment'], 'beginner_intake':data.get('beginner_intake_i18n',{}).get(lang,data['beginner_intake'])}


def _guide_sections(text):
    """Split Markdown at headings, ignoring headings inside fenced examples."""
    sections = []
    body = []
    title, level, fence = 'Introduction', 0, None
    for line in text.splitlines(keepends=True):
        marker = re.match(r'^\s*(`{3,}|~{3,})', line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        heading = None if fence or marker else re.match(r'^(#{1,6})[ \t]+(.+?)\s*$', line)
        if heading:
            if ''.join(body).strip():
                sections.append(dict(id=str(len(sections)), title=title, level=level, text=''.join(body)))
            title, level, body = heading.group(2), len(heading.group(1)), []
        body.append(line)
    if ''.join(body).strip():
        sections.append(dict(id=str(len(sections)), title=title, level=level, text=''.join(body)))
    return sections


def task_details(task_id, *, lang='ja', section=None, full=False):
    """Return verified contracts, advisory guidance and a guide section index.

    Select another section by its returned ID, or request full=True explicitly.
    Source-language fallback remains labelled; no solver or network is started.
    """
    if lang not in ('en','ja'):
        raise ValueError('lang must be en or ja')
    if type(full) is not bool or (section is not None and not isinstance(section, str)):
        raise ValueError('full must be boolean; section must be a returned string ID')
    if full and section is not None:
        raise ValueError('choose a section or full guide, not both')
    data = load()
    task=next((t for t in data['tasks'] if t['id']==task_id),None)
    if task is None:
        raise ValueError('unknown task ID: '+str(task_id))
    result=dict(task)
    result['global_advisory'] = data['global_advisory']
    registry = json.loads(files('salmonpy').joinpath('contracts.json').read_text(encoding='utf-8'))
    result['contract_details'] = {}
    for identifier in task['contracts']:
        checks = {check for use in task['contract_bindings'][identifier] for check in use['checks']}
        record = registry['contracts'][identifier]
        result['contract_details'][identifier] = {
            'enforcement': record['enforcement'],
            'evidence': [item for item in record['evidence'] if item['check'] in checks],
            'version_compatibility': record['version_compatibility'],
        }

    result['intent']=task.get('intent_i18n',{}).get(lang,task['intent'])
    references=task['instructions']
    selected=next((item for item in references if item['heading']==lang),references[0])
    name=selected['document']
    text=data['documents'][name]['sections'][0]['text']
    sections=_guide_sections(text)
    if section is not None:
        chosen=next((item for item in sections if item['id']==section),None)
        if chosen is None:
            raise ValueError("unknown section ID; retrieve this task's section index first")
    else:
        preferred=task.get('guide_section',{}).get(selected['heading'])
        first=next((item for item in sections if item['text'].split('\n',1)[-1].strip()),sections[0])
        chosen=next((item for item in sections if item['title']==preferred),first)
    result['instructions']=[dict(heading=selected['heading'], text=text if full else chosen['text'])]
    result['instruction_sections']=[{k:item[k] for k in ('id','title','level')} for item in sections]
    result['instruction_document']=name
    result['instruction_scope']='full' if full else 'section'
    result['selected_section']=None if full else chosen['id']
    result['section_note']='Section text excludes child sections; use the index for setup, clocks, examples and limitations. Contract references and advisory guidance always remain included. Section IDs belong to this task, guide language and catalog version. Preserve the returned section_command language.'
    command='python -m salmonpy.manual --lang '+lang+' --task '+task_id
    result['section_command']=command+' --section SECTION_ID'
    result['full_command']=command+' --full'
    result['instruction_language']=selected['heading'] if selected['heading'] in ('ja','en') else 'source'
    result['translation_available']=selected['heading']==lang
    result['requested_language']=lang
    return result


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    import sys
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang',choices=('en','ja'),default='ja')
    parser.add_argument('--task',help='exact task ID; return contracts, advisory guidance, a section and its index')
    parser.add_argument('--section',help='guide section ID returned by --task')
    parser.add_argument('--full',action='store_true',help='explicitly return the full selected-language guide')
    parser.add_argument('--dump-json', action='store_true', help='export the entire assembled catalog as JSON')
    parser.add_argument('--limit',type=int,default=5,help='maximum search summaries (default5)')
    parser.add_argument('--all-fields',action='store_true',
                        help='search: also return per-task advisory/bindings/environment and catalog-wide blocks '
                             '(task_catalog, global_advisory, sources); default output is compact')
    parser.add_argument('query',nargs='*')
    args=parser.parse_args()
    if args.dump_json and (args.query or args.task or args.section is not None or args.full):
        parser.error('--dump-json cannot be combined with query/task/section/full')
    if (args.section is not None or args.full) and not args.task:
        parser.error('--section and --full require --task')
    if args.task and args.query:
        parser.error('choose either a query or --task TASK_ID')
    if args.all_fields and not args.query:
        parser.error('--all-fields applies only to a search query')
    try:
        if args.dump_json:
            result = load()
        elif args.task:
            result=task_details(args.task,lang=args.lang,section=args.section,full=args.full)
        elif args.query:
            result=search(' '.join(args.query),lang=args.lang,limit=args.limit,compact=not args.all_fields)
        else:
            result=load()['getting_started_i18n'][args.lang]
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
