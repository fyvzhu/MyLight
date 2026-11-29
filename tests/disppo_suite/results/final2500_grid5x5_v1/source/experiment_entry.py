import fcntl, json, os, sys
from pathlib import Path
from adapt import install_value_scale, install_checkpoint_rotation, recover
install_value_scale(json.loads(os.environ['UNICORN_EXPERIMENT_CASE']))
install_checkpoint_rotation()
case=Path(sys.argv[sys.argv.index('--case')+1]);mode=sys.argv[sys.argv.index('--mode')+1]
with (case/'operation_worker.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if mode=='train':
        completed=recover(case)
        from long_trace import trim_log
        trim_log(case/'mechanism.jsonl',completed)
        import torch, parameters
        parameters.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if os.environ.get('UNICORN_EXPERIMENT_DEVICE')=='cuda':
            torch.set_num_threads(1)
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get('DISPPO_GPU_FRACTION','0.20')))
    from _native_entry import main
    main()
