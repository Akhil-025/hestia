"""Run a million made-up requests through the rules that need no language model, and count wrong answers."""
import collections,json,hashlib,multiprocessing,time
from core.slot_extract import extract_slots
from core.known_routes import known_route
from modules.hecate import HecateEngine
from modules.hecate.intent_registry import INTENT_MODULE_MAP as M
H=HecateEngine(); active=sorted(set(M.values()))
def cases(i):
 """Ten requests with their right answers.

 Args:
     i (int): Which set; each number gives other words.

 Yields:
     tuple: Family, request, intent and entities.
 """
 x=str(i+1); a=['pump','housing','shaft','gear','bracket','motor','valve','compressor','bearing','fan'][i%10]
 b=['review','inspection','test','design','delivery','repair','assembly','purchase','audit','order'][i//10%10]
 label=f'{a} {b} {i//100+1}'
 t=f'tomorrow at {i%12+1}:{i//12%60:02}pm'
 yield 'note','Take a note: '+label,'take_note',dict(content=label)
 yield 'habit','Add a habit: review '+label,'add_habit',dict(name='review '+label)
 yield 'expense',f'I spent ₹{x} on {a} {b}','pluto_log_expense',dict(amount=x,currency="INR",description=a+' '+b)
 yield 'event',f'Create an event {t} called {label}','create_event',dict(title=label,time=t)
 yield 'event_on',f'Schedule a meeting called Discussion on {label} {t}','create_event',dict(title='Discussion on '+label,time=t)
 yield 'poem','Write a poem about '+label,'orpheus_write_poem',dict(topic=label)
 yield 'brainstorm','Brainstorm ideas for '+label,'orpheus_brainstorm',dict(topic=label)
 yield 'proofread','Proofread this sentence: Check '+label,'metis_correct_text',dict(text='Check '+label)
 yield 'question',f'Did I spend ₹{x} on {a} {b}?',None,{}
 yield 'note_this','Take a note thistle '+label,'take_note',dict(content='thistle '+label)
def run(k):
 """Check ten thousand sets.

 Args:
     k (int): Which batch.

 Returns:
     list: Batch, counts, examples of faults, digest of the requests and seconds.
 """
 counts=collections.Counter(); examples={}; sha=hashlib.sha256();start=time.time()
 for i in range(k*10000,(k+1)*10000):
  for f,q,it,ent in cases(i):
   try:
    r=extract_slots(q) or known_route(q,M)
    d=H.decide(q,dict(r or {'intent':'chat'},confidence=.97),active)
    status=('write' if r and r['intent']=='pluto_log_expense' else 'ok') if it is None else 'miss' if not r else 'intent' if r['intent']!=it else 'owner' if d['primary']!=M[it] else 'entities' if r['entities']!=ent else 'ok'
   except Exception as e: status='exception';r=str(e)
   sha.update((q+'\n').encode());counts[f+' '+status]+=1
   if status!='ok': examples.setdefault(f+' '+status,[q,ent,r])
 return [k,dict(counts),examples,sha.hexdigest(),time.time()-start]
if __name__=='__main__':
 with multiprocessing.Pool(5) as p:
  for row in p.imap(run,range(10)):print(json.dumps(row,ensure_ascii=False),flush=True)
