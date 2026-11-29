import json, os, sys, fcntl, contextlib
from pathlib import Path
from adapt import install_value_scale, install_checkpoint_rotation, recover
install_value_scale(json.loads(os.environ["UNICORN_EXPERIMENT_CASE"]))
install_checkpoint_rotation()
is_train="--mode" in sys.argv and sys.argv[sys.argv.index("--mode")+1]=="train"
case=Path(sys.argv[sys.argv.index("--case")+1])
context=(case/"training_worker.lock").open("w") if is_train else contextlib.nullcontext(None)
with context as lock:
    if is_train:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("[Resume] Previous training child still running; waiting for its case lock",flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        recover(case)
    from _native_entry import main
    main()
