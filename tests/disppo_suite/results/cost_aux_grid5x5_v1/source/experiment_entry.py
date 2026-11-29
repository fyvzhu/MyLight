import json, os, sys, fcntl
from pathlib import Path
from adapt import install_value_scale, install_checkpoint_rotation, recover
install_value_scale(json.loads(os.environ['UNICORN_EXPERIMENT_CASE']))
install_checkpoint_rotation()
case = Path(sys.argv[sys.argv.index('--case')+1])
mode = sys.argv[sys.argv.index('--mode')+1]
with (case/'operation_worker.lock').open('w') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('[Resume] Previous child still owns the case; waiting without interrupting it', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    if mode == 'train':
        completed = recover(case)
        from cost_adapter import trim_log
        trim_log(case/'cost_losses.jsonl', completed)
    from _native_entry import main
    main()
