"""Pause an existing unified run and return a recoverable milestone."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import shutil
import signal
import time
import uuid

from .common import atomic_json, digest, fingerprint, lock, read
from .migration import checked_pointer, completed_files, verify_completed
from scripts.exchange_artifacts import Transport, deliver, prepare, safe_path


def request_pause(suite):
    """Signal only the live unified supervisor that owns this exact kernel lock."""
    from errno import EAGAIN, EACCES
    supervisor_lock = suite / 'progress-supervisor.lock'
    try:
        with lock(supervisor_lock):
            return None  # Already quiescent, or an inner runner needs time to exit.
    except OSError as error:
        if error.errno not in (EAGAIN, EACCES):
            raise
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise ValueError('Press Ctrl-C once in the original training terminal, then rerun snapshot')
    heartbeat = read(suite / 'display-heartbeat.json')
    pid = heartbeat['supervisor_pid']
    if heartbeat['schema'] != 'qkan-unified-supervisor.v1' or type(pid) is not int or pid <= 1:
        raise ValueError('Original unified supervisor heartbeat required')
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return None
    try:
        proc = Path('/proc') / str(pid)
        argv = (proc / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        for fd in (proc / 'fd').iterdir():
            if fd.resolve() == supervisor_lock and any(
                    line.startswith('lock:') and line.split()[2:6] == ['FLOCK','ADVISORY','WRITE',str(pid)]
                    for line in (proc / 'fdinfo' / fd.name).read_text().splitlines()):
                break
        else:
            raise ValueError('Supervisor lock owner unconfirmed; pause in the original terminal')
        if not any(Path(arg).name == 'experiment.py' for arg in argv) or 'resume' not in argv:
            raise ValueError('Original unified resume process required')
        active = [name for name,state in read(suite/'status.json').items() if state['state']=='running']
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        return active
    except (FileNotFoundError, ProcessLookupError):
        return None
    finally:
        os.close(descriptor)


@contextmanager
def quiescent(suite, names, timeout=180):
    """Wait for the formal controller and every worker to release their locks."""
    from errno import EAGAIN, EACCES
    deadline = time.monotonic() + timeout
    paths = [suite/'progress-supervisor.lock', suite/'suite.lock',
             *(suite/'jobs'/name/'worker.lock' for name in sorted(names))]
    with ExitStack() as held:
        while True:
            try:
                for path in paths:
                    held.enter_context(lock(path))
            except OSError as error:
                held.close()
                if error.errno not in (EAGAIN, EACCES) or time.monotonic() >= deadline:
                    raise
                time.sleep(1)
            else:
                break
        yield


def stage(root, suite, directory, jobs):
    """Validate before staging. Keep immutable weights/generations available for retry."""
    from .runner import return_files
    from scripts.experiment import private_function
    stage_files = private_function(return_files, ROOT=root)
    states = read(suite/'status.json')
    if any(state['state'] == 'running' for state in states.values()):
        raise ValueError('Suite still reports a running job; inspect pause status before export')
    paths = [name for name in ('suite.json', 'status.json', 'task-order.json', 'mamba-input.json',
                                'mamba-ready.json', 'mega-policy.json', 'migration-source/plan.json')
             if (suite/name).is_file()]
    metrics, recovery, unfinished = [], {}, []
    for job in jobs:
        name = job['id']
        folder = suite/'jobs'/name
        prefix = 'jobs/'+name+'/'
        config = read(folder/'config.json')
        if fingerprint(config) != job['config_sha256']:
            raise ValueError('Configuration fingerprint changed: '+name)
        paths.append(prefix+'config.json')
        status = states[name]
        if (folder/'summary.json').is_file() or status['state'] == 'computed':
            verified = (verify_completed(suite, job) if job.get('preserved_completion')
                        else completed_files(folder, config))
            summary = read(folder/'summary.json')
            paths.extend(prefix+filename for filename in verified['files'])
            metrics.append(dict(job=name, model=config['model'], task=config['task'], seed=config['seed'],
                source_revision=config['source_revision'], config_sha256=summary['config_sha256'],
                summary_sha256=verified['files']['summary.json'], data_hashes=summary['data_hashes'],
                protocol_sha256=config['protocol_sha256'], epochs=config['epochs'],
                optimizer_steps=summary['optimizer_steps'], best_epoch=summary['best_epoch'],
                training_seconds=summary['training_seconds'], validation=metric(summary['validation']),
                test=metric(summary['test'])))
        else:
            unfinished.append(name)
            latest = folder/'checkpoints/latest.json'
            if latest.is_file():
                pointer, generation = checked_pointer(folder)
                for previous in pointer.get('previous', []):
                    name_part = previous['file']
                    safe_path(name_part)
                    path = folder/'checkpoints'/name_part
                    if path.name != name_part or path.is_symlink() or digest(path) != previous['sha256']:
                        raise ValueError('Previous checkpoint differs: '+name)
                    paths.append(prefix+'checkpoints/'+name_part)
                paths.extend((prefix+'checkpoints/latest.json', prefix+'checkpoints/'+generation.name))
                recovery[name] = dict(step=pointer['step'], sha256=pointer['sha256'])
            elif status['state'] != 'pending' or status.get('started_training'):
                raise ValueError('Started unfinished job has no verified checkpoint: '+name)
        for filename in ('mega-execution.json', 'mamba-fused-execution.json'):
            if (folder/filename).is_file():
                paths.append(prefix+filename)
    if not metrics:
        raise ValueError('No completed results to export')
    for relative in dict.fromkeys(paths):
        src = suite/relative
        target = directory/relative
        if src.resolve() != src or not src.is_file():
            raise ValueError('Expected a regular in-Suite source: '+relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in ('.pt', '.pkl', '.msgpack'):
            try:
                os.link(src, target)
                continue
            except OSError:
                pass
        shutil.copyfile(src, target)
    bundle = dict(schema='qkan-baseline-milestone.v1', suite=suite.name, snapshot=directory.name,
                  source_revision=read(suite/'mamba-input.json')['source_revision'],
                  manifest_sha256=digest(suite/'suite.json'), total_jobs=len(jobs),
                  unfinished=unfinished, recovery=recovery, results=metrics)
    atomic_json(directory/'results.json', bundle)
    mappings = []
    for relative in dict.fromkeys([*paths, 'results.json']):
        mappings.extend(stage_files(directory/relative, relative))
    atomic_json(directory/'delivery.json', prepare(root,'baseline-milestone',directory.name,mappings))
    return bundle


def metric(value):
    # Publish scalar metrics only. Worker logs, examples and arrays stay private.
    return {key: value[key] for key in ('accuracy', 'loss', 'samples')}


def snapshot(root, suite, retry=None):
    from .exchange_config import load
    from scripts.experiment import validate_executor, queue_read
    if os.name != 'posix' or validate_executor(root,suite) != 'mamba-fused':
        raise ValueError('Use the existing collaborator Mamba continuation Suite')
    settings = load()
    parent = suite/'milestones'
    if retry:
        safe_path(retry)
        if Path(retry).name != retry:
            raise ValueError('Supply a snapshot ID')
        directory = parent/retry
        if directory.resolve() != directory:
            raise ValueError('Snapshot must be in the original Suite')
    else:
        jobs = read(suite/'suite.json')['jobs']
        for job in jobs:
            if Path(job['id']).name != safe_path(job['id']):
                raise ValueError('Invalid Suite job identity')
        print('正在请求安全暂停，等待训练保存并释放锁…',flush=True)
        active = request_pause(suite)
        with quiescent(suite,[job['id'] for job in jobs]):
            states = read(suite/'status.json')
            for name in active or ():
                folder = suite/'jobs'/name
                if (folder/'summary.json').is_file():
                    continue
                saved = read(folder/'status.json')
                pointer,_ = checked_pointer(folder)
                if (states[name]['state']!='paused' or saved['state']!='paused'
                        or saved['step']!=pointer['step']):
                    raise ValueError('Pause checkpoint not confirmed: '+name)
            if (suite/'task-order.json').exists():
                queue_read(suite,read)
            directory = parent/(suite.name+'--'+uuid.uuid4().hex[:12])
            if parent.resolve() != parent:
                raise ValueError('Snapshot directory escapes the original Suite')
            directory.mkdir(parents=True)
            bundle = stage(root,suite,directory,jobs)
            print(f"已校验 {len(bundle['results'])} 项结果，待续跑任务 {len(bundle['unfinished'])} 项",flush=True)
            for name, progress in bundle['recovery'].items():
                print(f"{name} 最新完整断点 Step {progress['step']}",flush=True)
    if not (directory/'delivery.json').is_file():
        raise ValueError('Snapshot staging did not complete; take a new snapshot')
    print('Snapshot: '+directory.name,flush=True)
    print('回传失败可用 snapshot --suite 原Suite --retry '+directory.name,flush=True)
    with lock(directory/'upload.lock'):
        manifest_path = directory/'delivery.json'
        if read(manifest_path)['target_dir'] != 'qkan-mamba/baseline-milestone/'+directory.name:
            raise ValueError('Snapshot manifest target changed')
        transport = Transport(settings['PROJECT_EXCHANGE_URL'],settings['PROJECT_EXCHANGE_TOKEN'],
                              settings['PROJECT_EXCHANGE_CA_FILE'])
        receipt = deliver(root,manifest_path,transport)
        # Commit the remote milestone only after every artifact's receipt matches.
        body = (directory/'delivery.json').read_bytes()
        remote = receipt['target_dir']+'/delivery.json'
        _, result = transport.request('PUT','/upload/'+remote,body,len(body))
        if (result.get('path') != remote or result.get('sha256') != digest(directory/'delivery.json')
                or result.get('size_bytes') != len(body)):
            raise ValueError('Final snapshot receipt differs')
    print('回传已核验：'+receipt['target_dir'],flush=True)
    print('实验保持暂停，使用原 resume 命令即可续跑。',flush=True)
    return 0
