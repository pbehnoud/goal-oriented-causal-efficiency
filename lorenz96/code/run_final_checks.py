"""Run equal-work timings and random-start checks after the numerical studies."""
from pipeline import arguments,require_status,run_tasks


def main():
    args=arguments(__doc__)
    if not args.dry_run:require_status('results/extensions_status.json')
    tasks=[['benchmark_equal_work.py','--dim',str(n),'--rep',str(r),'--source','work']
           for n in (40,80,160,320) for r in range(3)]
    tasks.extend([['check_random_starts.py','--dim',str(n),'--source','work'] for n in (40,320)])
    run_tasks(tasks,status='checks/final_checks_status.json',prefix='final_checks',**vars(args))


if __name__=='__main__':main()
