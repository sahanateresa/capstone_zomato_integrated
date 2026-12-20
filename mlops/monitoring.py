from collections import deque
import numpy as np
TOTAL=0;ERRORS=0;FLAGS=deque(maxlen=100);LATENCIES=[]
def record(latency_ms,flag=None,error=False):
 global TOTAL,ERRORS
 TOTAL+=1;ERRORS+=int(error);LATENCIES.append(latency_ms)
 if flag is not None:FLAGS.append(int(flag))
def metrics():
 return {'total_predictions':TOTAL,'total_errors':ERRORS,'recent_flag_share':float(np.mean(FLAGS)) if FLAGS else 0.,'p50_ms':float(np.percentile(LATENCIES,50)) if LATENCIES else 0.,'p95_ms':float(np.percentile(LATENCIES,95)) if LATENCIES else 0.,'p99_ms':float(np.percentile(LATENCIES,99)) if LATENCIES else 0.}
