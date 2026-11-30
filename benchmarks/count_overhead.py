"""Compare per-candidate exact counting and final-admission counting offline."""
import json
from context_weaver.core import Agent, Chunk, Harness
from context_weaver.providers import Mock


class SimulatedCounter(Mock):
    count_mode = 'simulated_remote_byte_proxy'
    def __init__(self, final_only):
        self.remote_count = final_only


def main():
    agents = [Agent('a','Analyze architecture',('impact',),('docs/',),64),
              Agent('b','Review architecture',('impact',),('docs/',),64)]
    chunks = [Chunk(f'docs/{i:03}:1','impact ' + 'x'*30) for i in range(100)]
    results = {}
    for name, mode in [('per_candidate',False),('final_admission',True)]:
        r = Harness(SimulatedCounter(mode), agents, 40000, 128).run('impact', chunks)
        results[name] = {k:r[k] for k in ('count_calls','input_admission_total','charged')}
        results[name]['completion_calls'] = len(r['calls'])
    assert results['per_candidate']['input_admission_total'] == results['final_admission']['input_admission_total']
    results['count_call_reduction_fraction'] = 1-results['final_admission']['count_calls']/results['per_candidate']['count_calls']
    print(json.dumps(results,indent=2))

if __name__ == '__main__': main()
