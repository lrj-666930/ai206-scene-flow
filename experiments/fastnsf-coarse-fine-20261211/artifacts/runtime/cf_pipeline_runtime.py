"""Supervise the actual GPU experiment; no passwords or credentials required."""
import csv,json,os,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path('/root/autodl-tmp/fastnsf_coarse_fine_20261211')
OUT=ROOT/'results'
ENV=ROOT/'env/bin/python'
STAGES=['validate','references','evaluate','diagnose']


def dump(value):
    temp=ROOT/'progress.tmp'
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(ROOT/'progress.json')


def telemetry(stage,writer,stream):
    fields='pstate,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used'
    r=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],
                     capture_output=True,text=True,timeout=15)
    if r.returncode==0:
        for row in csv.reader(r.stdout.splitlines()):
            writer.writerow([time.time(),stage]+[s.strip() for s in row]);stream.flush()


def main():
    os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0')
    OUT.mkdir(exist_ok=True)
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    started=time.time()
    with (OUT/'resource_telemetry.csv').open('a',newline='') as stream:
        writer=csv.writer(stream)
        if stream.tell()==0:
            writer.writerow(['time_unix','stage','pstate','clock_mhz','temperature_c','power_w','util_percent','memory_mib'])
        for stage in STAGES:
            with (logs/(stage+'.log')).open('ab') as log:
                child=subprocess.Popen([str(ENV),'-u',str(ROOT/'code/experiment.py'),'--stage',stage,'--out',str(OUT)],
                                       stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
                while True:
                    count=len(list((OUT/stage).glob('*/metrics.json')))
                    status=dict(state='running',stage=stage,completed=count,pid=os.getpid(),child_pid=child.pid,
                                started_at=started,updated_at=time.time())
                    dump(status)
                    telemetry(stage,writer,stream)
                    code=child.poll()
                    if code is not None:
                        break
                    time.sleep(15)
                if code:
                    dump(dict(status,state='failed',exit_code=code,log=str(logs/(stage+'.log'))))
                    raise RuntimeError(f'{stage} failed with exit {code}')
            print('STAGE_COMPLETE',stage,flush=True)
        dump(dict(state='measurements_complete',started_at=started,finished_at=time.time(),pid=os.getpid(),
                  counts={stage:len(list((OUT/stage).glob('*/metrics.json'))) for stage in STAGES}))
        print('ALL_GPU_MEASUREMENTS_COMPLETE',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
