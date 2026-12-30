"""Check that two simultaneous yeses carry out a waiting change only once."""
from types import SimpleNamespace as S
from threading import Lock,Barrier
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock,patch
from modules.hestia import orchestrator as o
from collections import Counter
import time
original=o._classify_yes_no
def simultaneous(text):
 """Read a reply only once both threads have arrived, so that they race.

 Args:
     text (str): The reply.

 Returns:
     Optional[bool]: What the real reader makes of it.
 """
 gate.wait(timeout=5)
 return original(text)
hist=Counter()
with ThreadPoolExecutor(2) as pool, patch.object(o,'_classify_yes_no',simultaneous):
 for run in range(100):
  gate=Barrier(2)
  h=S(_pending=S(created_at=time.time(),module='dummy',intent='dummy',label='dummy'),_lock=Lock(),_execute_confirmed=Mock(return_value='dummy'))
  ans=list(pool.map(lambda q:o.HestiaOrchestrator._resolve_pending(h,q),['yes','yes']))
  hist[h._execute_confirmed.call_count]+=1
print('Dummy callback invocations per trial, synchronized after both readers see the pending record',hist)

assert hist == Counter({1:100}), hist
