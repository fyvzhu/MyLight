"""Bounded parallel processes, line streaming, heartbeat and owned-process cleanup."""
import asyncio
import json
import os
from pathlib import Path
import signal
import time


async def pool(jobs, parallel, output):
    """Each job owns a process group; never signals an unrelated process/session."""
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    slots=asyncio.Semaphore(parallel)
    active={};peak=[0];events=[]
    async def one(job):
        async with slots:
            name=job['name'];start=time.monotonic()
            proc=await asyncio.create_subprocess_exec(*job['command'],cwd=job['cwd'],env=job['env'],
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT,start_new_session=True)
            active[name]=proc;peak[0]=max(peak[0],len(active))
            events.append({'event':'start','name':name,'pid':proc.pid,'active':len(active)})
            print(f'[Parallel] started {name}; active={len(active)}/{parallel}',flush=True)
            pending=b''
            try:
                with (output/(name+'.console.log')).open('a') as log:
                    while True:
                        try:
                            chunk=await asyncio.wait_for(proc.stdout.read(16384),timeout=30)
                        except asyncio.TimeoutError:
                            print(f'[{name}][Heartbeat] child active; elapsed={time.monotonic()-start:.0f}s',flush=True)
                            continue
                        if not chunk:
                            break
                        pending+=chunk
                        while b'\n' in pending:
                            line,pending=pending.split(b'\n',1)
                            line=line.decode(errors='replace')
                            log.write(line+'\n');log.flush()
                            print(f'[{name}] {line}',flush=True)
                    if pending:
                        log.write(pending.decode(errors='replace')+'\n')
                code=await proc.wait()
                events.append({'event':'finish','name':name,'exit_code':code})
                if code:
                    raise RuntimeError(f'{name} exited {code}; resume the SAME command after inspecting its log')
            finally:
                if proc.returncode is None:
                    # This process group was created above, exclusively for this job.
                    try:os.killpg(proc.pid,signal.SIGINT)
                    except ProcessLookupError:pass
                    try:await asyncio.wait_for(proc.wait(),timeout=45)
                    except asyncio.TimeoutError:
                        try:os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                        try:await asyncio.wait_for(proc.wait(),timeout=10)
                        except asyncio.TimeoutError:
                            try:os.killpg(proc.pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                            await proc.wait()
                active.pop(name,None)
    tasks=[asyncio.create_task(one(j)) for j in jobs]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        value={'parallel_limit':parallel,'maximum_active_children':peak[0],'events':events}
        tmp=output/'scheduler.json.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(output/'scheduler.json')
    return value
